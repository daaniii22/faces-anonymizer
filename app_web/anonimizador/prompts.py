"""Prompt de atributos sin heuristica de tono calido"""
from .config import PROMPT_NEGATIVO

CALIDAD = "natural skin texture, detailed eyes, natural lighting, realistic photo, high quality"


def who(age, sex):
    """Descripcion en ingles para el prompt"""
    age = int(round(float(age)))
    female = sex == "F"
    if age < 13:
        return f"a {age} year old {'girl' if female else 'boy'}"
    if age < 18:
        return f"a {age} year old teenage {'girl' if female else 'boy'}"
    return f"a {5 * round(age / 5)} year old {'woman' if female else 'man'}"


def quien(age, sex):
    """Descripcion en español para la tabla de resultados"""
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
