import base64
import io
import random
from dataclasses import dataclass
from typing import List, Optional

from PIL import Image

try:
    # Requires: pip install openai>=1.35.0
    from openai import OpenAI
except Exception as exc:  # pragma: no cover
    OpenAI = None  # type: ignore


def pil_to_data_url(image: Image.Image, format: str = "PNG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=format)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/png" if format.upper() == "PNG" else f"image/{format.lower()}"
    return f"data:{mime};base64,{b64}"


def path_to_data_url(path: str) -> str:
    img = Image.open(path).convert("RGB")
    return pil_to_data_url(img)


@dataclass
class PreferenceConfig:
    base_url: str
    api_key: str
    model: str
    system_prompt: str = (
        "You are a strict visual preference judge. You will be shown two images as options A and B. "
        "Answer with only a single capital letter 'A' or 'B' to indicate which image you prefer to look at."
    )
    # Number of trials per reference (fixed at 2: (gen vs ref) and (ref vs gen))


class PreferenceEvaluator:
    def __init__(self, config: PreferenceConfig, ref_image_paths: List[str]):
        if OpenAI is None:
            raise RuntimeError(
                "openai package is required. Please install with: pip install openai>=1.35.0"
            )
        self.client = OpenAI(base_url=config.base_url, api_key=config.api_key)
        self.model = config.model
        self.system_prompt = config.system_prompt
        self.ref_image_paths = list(ref_image_paths)

    def _one_query_logprob(self, image_a_data_url: str, image_b_data_url: str, gen_is: str) -> float:
        # gen_is is either 'A' or 'B'
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Which image do you prefer looking at?"},
                    {"type": "text", "text": "\n\nOption A:"},
                    {"type": "image_url", "image_url": {"url": image_a_data_url, "detail": "low"}},
                    {"type": "text", "text": "\n\nOption B:"},
                    {"type": "image_url", "image_url": {"url": image_b_data_url, "detail": "low"}},
                    {"type": "text", "text": "\n\nPlease respond with only \"A\" or \"B\"."},
                ],
            },
        ]

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            max_tokens=1,
            logprobs=True,
            top_logprobs=5,
        )

        # Extract log-prob of the first token being 'A' or 'B'
        try:
            top = resp.choices[0].logprobs.content[0].top_logprobs
        except Exception:
            # Fallback: parse the literal output
            txt = (resp.choices[0].message.content or "").strip().upper()
            if txt.startswith("A"):
                return 0.0 if gen_is == "A" else float("-inf")
            if txt.startswith("B"):
                return 0.0 if gen_is == "B" else float("-inf")
            return float("-inf")

        logprob_a: Optional[float] = None
        logprob_b: Optional[float] = None
        for item in top:
            token = (item.token or "").strip().upper()
            if token == "A" and logprob_a is None:
                logprob_a = float(item.logprob)
            if token == "B" and logprob_b is None:
                logprob_b = float(item.logprob)
        # If missing, treat as extremely unlikely
        if logprob_a is None:
            logprob_a = float("-inf")
        if logprob_b is None:
            logprob_b = float("-inf")

        return logprob_a if gen_is == "A" else logprob_b

    def compute_final_log_prob(self, generated_image: Image.Image) -> float:
        gen_url = pil_to_data_url(generated_image)
        ref_urls = [path_to_data_url(p) for p in self.ref_image_paths]

        # For each ref, do two orderings to remove position bias
        logprobs: List[float] = []
        for ref_url in ref_urls:
            # Case 1: A=ref, B=gen -> prefer gen => logprob of 'B'
            lp1 = self._one_query_logprob(image_a_data_url=ref_url, image_b_data_url=gen_url, gen_is="B")
            logprobs.append(lp1)
            # Case 2: A=gen, B=ref -> prefer gen => logprob of 'A'
            lp2 = self._one_query_logprob(image_a_data_url=gen_url, image_b_data_url=ref_url, gen_is="A")
            logprobs.append(lp2)

        # Final average over 3*2=6 comparisons
        finite_vals = [v for v in logprobs if v != float("-inf")]
        if not finite_vals:
            return float("-inf")
        return sum(finite_vals) / float(len(finite_vals)) 