import torch.nn.functional as F
from transformers import T5ForConditionalGeneration


class RecommendationT5(T5ForConditionalGeneration):
    """Keep upstream T5 intact; LETTER only changes logits and their associated CE loss."""

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        temperature = getattr(self.config, "recommendation_temperature", 1.0)
        if temperature == 1.0:
            return super().forward(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs
            )
        if (
            labels is not None
            and kwargs.get("decoder_input_ids") is None
            and kwargs.get("decoder_inputs_embeds") is None
        ):
            kwargs["decoder_input_ids"] = self._shift_right(labels)
        return_dict = kwargs.pop("return_dict", self.config.use_return_dict)
        outputs = super().forward(
            input_ids=input_ids, attention_mask=attention_mask, labels=None, return_dict=True, **kwargs
        )
        outputs.logits = outputs.logits / temperature
        if labels is not None:
            outputs.loss = F.cross_entropy(
                outputs.logits.reshape(-1, self.config.vocab_size), labels.reshape(-1), ignore_index=-100
            )
        return outputs if return_dict else outputs.to_tuple()


def create_model(cfg, index):
    """Compatibility import; backbone selection lives in grb.models."""
    from .factory import create_model

    return create_model(cfg, index)


def load_model(path, index):
    from .factory import load_model

    return load_model(path, index)
