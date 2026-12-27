"""Independent development check of how tightly echoes follow likely storm areas.

Keep the existing storm calibrations and adjust only spatial concentration.
A high probability of a cloud or a light echo alone is insufficient to put
a strong echo at a particular point.
"""

from __future__ import annotations

from dataclasses import replace

from scripts.fart_moisture import storm_flux


def designs() -> dict[str, storm_flux.Setting]:
    versions = storm_flux.designs()
    base = versions["column"]
    b = base.rule
    response = b.base
    effect = response.main
    original = effect.texture

    def area(
        cutoff: float,
        slope: float,
        boost: float,
        confidence: float,
        *,
        detail: float = 0.23,
        drift: float = 0.65,
        occurrence: float = 0.015,
        fringe: float = 2.45,
        source: float = 0.25,
        texture: float = 0.16,
        organize: float = 0.46,
        memory: float = 0.0,
        force: float = 0.38,
        limit: float = 0.0,
        cap: float = 24.0,
        cores: float = 0.52,
    ) -> storm_flux.Setting:
        synth = replace(
            original,
            cutoff=cutoff,
            slope=slope,
            boost=boost,
            occurrence=occurrence,
            fringe=fringe,
            texture=texture,
            forcing=force,
            small=0.72,
            broad=0.055,
            weak=1.23,
            cores=cores,
            align=0.48,
            cap=cap,
        )
        r = replace(
            response,
            main=replace(effect, texture=synth, definite=0.0),
            drift=drift,
            confidence=confidence,
            pulse=detail,
            organize=organize,
        )
        params = replace(
            b,
            base=r,
            recenter=source,
            initiation=source * 0.55,
            mode="point",
            sustain=0.04,
            focus=0.02,
            limit=limit,
            strength=0.25,
            variable=detail,
        )
        return storm_flux.Setting(params, memory=memory)

    lean = area(0.171, 9.5, 1.36, 0.46)
    tight = area(0.188, 10.0, 1.62, 0.7)
    precise = area(
        0.191,
        10.0,
        1.8,
        0.62,
        detail=0.1,
        source=0.08,
        organize=0.2,
        drift=0.28,
        texture=0.1,
        force=0.28,
    )
    mixed = area(
        0.176, 10.0, 1.6, 0.35, detail=0.55, drift=1.0, source=0.38, organize=0.78
    )
    narrow = area(
        0.19,
        10.0,
        1.6,
        0.54,
        detail=0.63,
        drift=1.13,
        organize=0.63,
        texture=0.14,
        fringe=2.65,
    )
    return {
        "column": base,
        "lean": lean,
        "tight": tight,
        "precise": precise,
        "mixed": mixed,
        "narrow": narrow,
        "shadow": replace(narrow, memory=0.58, feed=0.36, survival=0.2),
        "guard": area(
            0.166,
            9.0,
            1.52,
            0.27,
            detail=0.28,
            drift=1.14,
            source=0.17,
            limit=0.35,
            texture=0.15,
            fringe=2.8,
        ),
        "cell": area(
            0.178,
            9.0,
            1.63,
            0.5,
            detail=0.82,
            drift=1.43,
            source=0.14,
            organize=0.66,
            texture=0.12,
            fringe=2.75,
        ),
        "patch": area(
            0.186,
            9.2,
            1.86,
            0.61,
            detail=0.51,
            drift=0.8,
            source=0.08,
            organize=0.38,
            texture=0.10,
            force=0.38,
            fringe=2.9,
            cap=26.0,
            cores=0.47,
        ),
        "ribbon": area(
            0.182,
            9.2,
            1.68,
            0.73,
            detail=0.41,
            drift=0.88,
            occurrence=0.05,
            source=0.26,
            organize=0.7,
            texture=0.12,
            fringe=2.87,
            cap=25.0,
        ),
    }
