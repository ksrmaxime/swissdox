# src/client_src.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import math
import os

os.environ.setdefault("ACCELERATE_USE_META_DEVICE", "0")


@dataclass(frozen=True)
class LLMConfig:
    model_path: str
    dtype: str = "bf16"          # "bf16" | "fp16" | "auto"
    trust_remote_code: bool = True
    max_model_len: int = 8192    # context window (vLLM only)
    backend: str = "transformers"  # "vllm" | "transformers"


class TransformersClient:
    def __init__(self, cfg: LLMConfig):
        if cfg.backend == "dummy":
            # TESTS UNIQUEMENT : pas de modèle, renvoie une réponse JSON fixe.
            self._backend = "dummy"
            return
        if cfg.backend == "vllm":
            self._init_vllm(cfg)
        elif cfg.backend == "transformers":
            self._init_transformers(cfg)
        else:
            raise ValueError(f"Unknown backend: '{cfg.backend}'. Choose 'vllm', 'transformers' or 'dummy' (tests).")

    # ------------------------------------------------------------------
    # vLLM backend (AWQ, GPTQ, BF16 — recommandé sur cluster)
    # ------------------------------------------------------------------
    def _init_vllm(self, cfg: LLMConfig):
        from vllm import LLM, SamplingParams

        self._backend = "vllm"
        self._SamplingParams = SamplingParams

        self.llm = LLM(
            model=cfg.model_path,
            dtype=cfg.dtype,
            trust_remote_code=cfg.trust_remote_code,
            max_model_len=cfg.max_model_len,
        )
        self.tok = self.llm.get_tokenizer()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    # ------------------------------------------------------------------
    # HuggingFace Transformers backend (pour Apertus etc.)
    # ------------------------------------------------------------------
    def _init_transformers(self, cfg: LLMConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._backend = "transformers"
        self.torch = torch

        self.tok = AutoTokenizer.from_pretrained(
            cfg.model_path,
            trust_remote_code=cfg.trust_remote_code,
        )

        # Decoder-only models require left-padding for correct generation
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

        dtype = torch.bfloat16 if cfg.dtype == "bf16" else torch.float16

        try:
            torch.set_default_device("cpu")
        except Exception:
            pass

        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_path,
            trust_remote_code=cfg.trust_remote_code,
            dtype=dtype,
            device_map=None,
            low_cpu_mem_usage=False,
        ).eval().to("cuda")

    # ------------------------------------------------------------------
    # Interface commune — identique peu importe le backend
    # ------------------------------------------------------------------
    def chat_many(
        self,
        system_prompt: str,
        user_prompts: List[str],
        temperature: float = 0.0,
        max_new_tokens: int = 200,
        max_input_tokens: int = 7168,
    ) -> List[str]:
        if not user_prompts:
            return []
        if self._backend == "dummy":
            return ['{"justification": "dummy", "stance": "NEUTRAL_STATEMENT"}' for _ in user_prompts]

        prompts: List[str] = []
        for up in user_prompts:
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": up},
            ]
            prompts.append(
                self.tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        if self._backend == "vllm":
            return self._generate_vllm(prompts, temperature, max_new_tokens)
        else:
            return self._generate_transformers(prompts, temperature, max_new_tokens, max_input_tokens)

    # ------------------------------------------------------------------
    # LOGIT PROBE — classification fermée sans génération de texte
    # ------------------------------------------------------------------
    def render_chat(self, system_prompt: str, user_prompt: str) -> str:
        """Prompt complet (chat template + début du tour assistant)."""
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        try:   # pas de bloc de "réflexion" : la 1re position générée doit être la réponse
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _encode(self, texts: List[str]):
        # Le chat template contient déjà le BOS : ne pas l'ajouter une 2e fois
        bos = getattr(self.tok, "bos_token", None)
        add_special = not (bos and texts and texts[0].startswith(bos))
        return add_special

    def resolve_choice_tokens(self, system_prompt: str, choices: Dict[str, List[str]]) -> Dict[str, List[int]]:
        """Pour chaque classe, ids du 1er token généré pour chacune de ses graphies
        ("YES", "Yes", "yes" ...), déterminés sur le VRAI chat template : on tokenise
        prompt + graphie et on prend le 1er token après le prompt."""
        base_txt = self.render_chat(system_prompt, "x")
        add_special = self._encode([base_txt])
        base = self.tok(base_txt, add_special_tokens=add_special)["input_ids"]
        out: Dict[str, List[int]] = {}
        for label, variants in choices.items():
            ids = []
            for v in variants:
                full = self.tok(base_txt + v, add_special_tokens=add_special)["input_ids"]
                if full[: len(base)] != base or len(full) <= len(base):
                    continue   # la graphie fusionne avec la fin du prompt : ignorée
                ids.append(full[len(base)])
                if len(full) - len(base) > 1:
                    print(f"[probe][WARN] '{v}' = {len(full) - len(base)} tokens "
                          f"{[self.tok.decode([t]) for t in full[len(base):]]} : seul le 1er est lu "
                          f"(préférer des réponses d'un seul token)", flush=True)
            out[label] = sorted(set(ids))
        labels = list(out)
        for i, a in enumerate(labels):
            if not out[a]:
                raise RuntimeError(f"Aucun token trouvé pour la classe {a} ({choices[a]})")
            for b in labels[i + 1:]:
                if set(out[a]) & set(out[b]):
                    raise RuntimeError(f"Classes {a} et {b} partagent un 1er token : {set(out[a]) & set(out[b])}")
        return out

    def choice_logprobs(
        self,
        system_prompt: str,
        user_prompts: List[str],
        choice_ids: Dict[str, List[int]],
        max_input_tokens: int = 7168,
    ) -> List[Dict[str, float]]:
        """Un seul forward pass (aucune génération) : log-probabilité, sur tout le
        vocabulaire, que le 1er token de la réponse soit chaque classe (somme des
        graphies de la classe)."""
        if not user_prompts:
            return []
        if self._backend == "dummy":
            return [{lab: math.log(0.5) for lab in choice_ids} for _ in user_prompts]
        if self._backend != "transformers":
            raise NotImplementedError("Logit probe : backend 'transformers' (ou 'dummy') uniquement.")

        torch = self.torch
        prompts = [self.render_chat(system_prompt, up) for up in user_prompts]
        enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=False,
                       add_special_tokens=self._encode(prompts))
        if enc["input_ids"].shape[1] > max_input_tokens:
            raise ValueError(f"Prompt de {enc['input_ids'].shape[1]} tokens > {max_input_tokens} : "
                             f"réduire le batch ou tronquer le texte en amont.")
        ids = enc["input_ids"].to(self.model.device)
        att = enc["attention_mask"].to(self.model.device)
        # padding à gauche : positions recalculées pour que chaque texte commence à 0
        pos = (att.long().cumsum(-1) - 1).clamp(min=0)

        with torch.inference_mode():
            # on ne calcule les logits QUE pour la dernière position (sinon
            # batch × longueur × vocabulaire ≈ plusieurs Go)
            hidden = self.model.get_decoder()(input_ids=ids, attention_mask=att, position_ids=pos).last_hidden_state
            logits = self.model.get_output_embeddings()(hidden[:, -1, :]).float()
            logp = torch.log_softmax(logits, dim=-1)

        res = []
        for i in range(logp.shape[0]):
            res.append({lab: float(torch.logsumexp(logp[i, tids], dim=0)) for lab, tids in choice_ids.items()})
        return res

    def _generate_vllm(self, prompts, temperature, max_new_tokens):
        sampling = self._SamplingParams(
            temperature=float(temperature),
            max_tokens=int(max_new_tokens),
        )
        outputs = self.llm.generate(prompts, sampling)
        return [out.outputs[0].text.strip() for out in outputs]

    def _generate_transformers(self, prompts, temperature, max_new_tokens, max_input_tokens):
        enc = self.tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_tokens,
        )
        enc = {k: v.to(self.model.device) for k, v in enc.items()}

        do_sample = float(temperature) > 0.0

        with self.torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=int(max_new_tokens),
                do_sample=do_sample,
                temperature=float(temperature) if do_sample else None,
                pad_token_id=self.tok.pad_token_id,
            )

        # decode only generated part: slice after the full input tensor length
        input_len = enc["input_ids"].shape[1]

        res: List[str] = []
        for i in range(out.shape[0]):
            gen_ids = out[i, input_len:]
            txt = self.tok.decode(gen_ids, skip_special_tokens=True)
            res.append(txt.strip())

        return res
