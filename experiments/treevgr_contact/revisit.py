"""Answer-step, option-restricted adaptation of ReVisiT for TreeVGR."""

import re
from contextlib import contextmanager

import torch
import torch.nn.functional as F


class AnswerRevisit:
    def __init__(self, model, tokenizer, prompt_ids, valid_opts, weight, seed, random_control, stats, top_k=16):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_ids.shape[1]
        self.image_rows = (prompt_ids[0] == model.config.image_token_id).nonzero().flatten()
        self.weight = weight
        self.seed = seed
        self.random_control = random_control
        self.stats = stats
        self.top_k = top_k
        self.choices = {}
        for prefix in ("", " ", "\n", "\n\n"):
            variants = [tokenizer.encode(prefix + option, add_special_tokens=False) for option in sorted(valid_opts)]
            if len(variants) >= 2 and all(len(ids) == 1 for ids in variants):
                group = tuple(ids[0] for ids in variants)
                if len(set(group)) == len(group):
                    for token in group:
                        self.choices.setdefault(token, group)
        self.cache = []
        self.head = model.get_output_embeddings() if self.image_rows.numel() and self.choices else None

    def capture(self, _module, args):
        states = args[0]
        if states.shape[1] == self.prompt_length:
            image_states = states[0].index_select(0, self.image_rows.to(states.device))
            self.cache.append(image_states.detach().cpu())

    def __call__(self, input_ids, scores):
        if not self.cache or self.stats.get("revisit_applied") or input_ids.shape[1] <= self.prompt_length:
            return scores
        recent = input_ids[0, max(self.prompt_length, input_ids.shape[1] - 16):].tolist()
        tail = self.tokenizer.decode(recent, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if re.search(r"<answer>\s*$", tail) is None:
            return scores
        self.stats["revisit_tag_seen"] = True
        choice = self.choices.get(int(scores[0].argmax()))
        if choice is None or not torch.isfinite(scores[0, list(choice)]).all():
            return scores

        # Use nearby vocabulary tokens to select the evidence. Selecting from
        # A/B alone almost always picks the token that reinforces the current answer.
        limit = min(self.top_k, scores.shape[-1])
        top_scores, top_tokens = torch.topk(scores[0], limit)
        support = list(dict.fromkeys((*choice, *top_tokens[torch.isfinite(top_scores)].tolist())))
        indices = torch.tensor(support, device=self.head.weight.device)
        weight = self.head.weight.index_select(0, indices)
        bias = self.head.bias.index_select(0, indices) if self.head.bias is not None else None
        visual = torch.cat([F.linear(states.to(weight), weight, bias).float().to(scores.device)
                            for states in self.cache], dim=0)
        base = scores[0, list(choice)].float()
        base_log = scores[0, support].float().log_softmax(dim=-1)
        visual_log = visual.log_softmax(dim=-1)
        midpoint = 0.5 * (base_log.exp() + visual_log.exp())
        # Match the public implementation's orientation of KL terms.
        divergence = (F.kl_div(base_log.expand_as(visual_log), midpoint, reduction="none")
                      + F.kl_div(visual_log, midpoint, reduction="none")).sum(dim=-1)
        best = int(divergence.argmin())
        options = visual_log[:, :len(choice)]
        centered = options - options.mean(dim=-1, keepdim=True)
        correction = centered[best]
        selected = best
        if self.random_control:
            eligible = centered.norm(dim=-1) > 1e-12
            eligible[best] = False
            candidates = eligible.nonzero().flatten()
            if not len(candidates):
                self.stats["revisit_random_unavailable"] = True
                self.cache.clear()
                return scores
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
            selected = int(candidates[int(torch.randint(len(candidates), (), generator=generator))])
            shuffled = centered[selected]
            correction = shuffled * (correction.norm() / shuffled.norm())

        # Keep the original score of the top option so answer formatting and
        # non-option token scores compete at the original level.
        reranked = base + self.weight * correction
        reranked = reranked + (base.max() - reranked.max())
        result = scores.clone()
        result[0, list(choice)] = reranked.to(scores.dtype)
        self.stats.update(revisit_applied=True, revisit_candidates=len(visual), revisit_selected=selected,
                          revisit_vocabulary_n=len(support),
                          revisit_changed=bool(reranked.argmax() != base.argmax()))
        self.cache.clear()
        return result


@contextmanager
def attach(model, processor):
    handles = []
    try:
        if processor.head is not None:
            decoder = model.model.language_model
            for layer in decoder.layers[::2]:
                handles.append(layer.register_forward_pre_hook(processor.capture))
            handles.append(decoder.norm.register_forward_hook(
                lambda module, _args, output: processor.capture(module, (output,))))
        yield
    finally:
        for handle in handles:
            handle.remove()
