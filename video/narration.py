"""Narration script for the digital-twin explainer video.

One entry per story beat. `id` matches the beat the manim scene builds; `text` is
what gets spoken (numbers spelled out where it helps the TTS prosody).
"""

SEGMENTS = [
    {
        "id": "intro",
        "text": (
            "What is a digital twin? It's a living model of a real thing. "
            "Not a photograph, but a mirror that moves. Sensors on the real "
            "object stream data into a computer model, so the model stays in "
            "step with reality."
        ),
    },
    {
        "id": "useful",
        "text": (
            "And once your model tracks the real thing, you can ask it questions. "
            "What happens next? And what should I do about it?"
        ),
    },
    {
        "id": "dials",
        "text": (
            "Twins differ on three dials. Who makes the decisions. How tightly "
            "the model grips the real system. And whether the model can rewrite "
            "itself to match reality."
        ),
    },
    {
        "id": "example",
        "text": (
            "Here's a real example, from construction. When you pour concrete, "
            "it heats itself as the cement cures. Too hot, and it cracks. Too "
            "cold, and it never gains strength. You have to keep it in a safe band."
        ),
    },
    {
        "id": "code",
        "text": (
            "The twin is a physics model of the pour. This is the real code. "
            "A heat balance, plus the chemical heat of hydration. Give it the "
            "weather and a control power, and it predicts the concrete's "
            "temperature, hour by hour."
        ),
    },
    {
        "id": "adaptive",
        "text": (
            "But a generic model is wrong. So the twin looks at real sensor logs "
            "and tunes itself. Watch the error fall. From thirty-nine degrees off, "
            "to a quarter of a degree. The model evolves to match the real world."
        ),
    },
    {
        "id": "agent",
        "text": (
            "Now put an agent in charge. Every hour it reads the twin, and chooses "
            "to heat or cool, to hold the safe band."
        ),
    },
    {
        "id": "results",
        "text": (
            "Here's what happens. With no control, the pour overheats past eighty "
            "degrees, and cracks. A simple thermostat saves it, but slams the "
            "cooling on and off. The learned agent sees the heat coming, and cools "
            "gently and early. Smooth, and always in the safe band."
        ),
    },
    {
        "id": "close",
        "text": (
            "That's a digital twin. A model that mirrors reality, adapts to it, "
            "and acts on it. From a single block of concrete, to an entire city."
        ),
    },
]
