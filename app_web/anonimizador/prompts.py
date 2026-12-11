"""Prompt de texto para Stable Diffusion.

Sin atributos, el prompt solo pide "una cara". Con atributos, incluye la edad
y el género de la persona original, para que la cara nueva encaje en la foto
(un niño sigue siendo un niño).

La edad y el género salen del estimador de InsightFace, que falla mucho con
niños, adolescentes y personas mayores. Por eso el usuario puede corregirlos
(`age`, `sex`) y añadir rasgos (`extra`, p. ej. "latino, piel morena"): si se
dan, mandan sobre la estimación."""
from .config import PROMPT_NEGATIVO

CALIDAD = "natural skin texture, detailed eyes, natural lighting, realistic photo, high quality"


def who(age, sex):
    """Persona en inglés para el prompt: 'a 4 year old boy', 'a 25 year old woman'."""
    age = int(round(float(age)))
    female = sex == "F"
    if age < 13:
        return f"a {age} year old {'girl' if female else 'boy'}"
    if age < 18:
        return f"a {age} year old teenage {'girl' if female else 'boy'}"
    return f"a {5 * round(age / 5)} year old {'woman' if female else 'man'}"


def quien(age, sex):
    """Lo mismo en español, para mostrarlo en la interfaz."""
    age = int(round(float(age)))
    female = sex == "F"
    if age < 13:
        p = "niña" if female else "niño"
    elif age < 18:
        p = "chica" if female else "chico"
    else:
        p = "mujer" if female else "hombre"
    return f"{p}, {age} años"


def build_prompt(face, use_attributes=True, age=None, sex=None, extra=""):
    extra = (extra or "").strip().strip(",").strip()
    extra = f", {extra}" if extra else ""
    if not use_attributes:
        return f"a photo of a person's face{extra}, {CALIDAD}", PROMPT_NEGATIVO
    age = face.age if age is None else age
    sex = face.sex if sex is None else sex
    return f"a photo of the face of {who(age, sex)}{extra}, {CALIDAD}", PROMPT_NEGATIVO
