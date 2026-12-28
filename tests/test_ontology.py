import pytest

from ouargla.ontology import map_diagnosis


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Glaucoma Cronico Simple", ["glaucoma"]),
        ("Glaucoma primario de angulo abierto .", ["glaucoma"]),
        ("Sospecha de glaucoma", ["glaucoma_suspect"]),
        ("Hipertension ocular", ["ocular_hypertension"]),
        ("Ocular hypertension", ["ocular_hypertension"]),
        ("HTO", ["ocular_hypertension"]),
        ("OHT", ["ocular_hypertension"]),
        (
            "Glaucoma cronico simple. Hipertension ocular",
            ["glaucoma", "ocular_hypertension"],
        ),
        ("RDP AO", ["dr", "dr_pdr"]),
        ("RDP activa", ["dr", "dr_pdr"]),
        ("RDP SEVERA+HV+DR", ["dr", "dr_pdr"]),
        ("RDNP Severa AO", ["dr", "dr_npdr"]),
        ("RDNP leve", ["dr", "dr_npdr"]),
        (
            "Retinopatia Diabetica no proliferativa",
            ["dr", "dr_npdr"],
        ),
        ("Retinopatia diabetica proliferativa", ["dr", "dr_pdr"]),
        (
            "non-proliferative diabetic retinopathy",
            ["dr", "dr_npdr"],
        ),
        (
            "nonproliferative diabetic retinopathy",
            ["dr", "dr_npdr"],
        ),
        ("Proliferative diabetic retinopathy", ["dr", "dr_pdr"]),
        ("Diabetic retinopathy", ["dr"]),
        ("EMD AO", ["dme"]),
        ("DME", ["dme"]),
        ("Edema macular diabetico", ["dme", "dr"]),
        ("Maculopathie diabetique", ["dme", "dr"]),
        ("DMAE seca AO", ["amd"]),
        ("DMLA", ["amd"]),
        ("Catarata senil", ["cataract"]),
        ("Cataracte", ["cataract"]),
        ("retina Otros", ["other_retinal"]),
        ("RETINOPATIA", ["other_retinal"]),
        ("ovcr od", ["other_retinal"]),
        ("Hemovitreo", ["other_retinal"]),
        ("Oclusion venosa central de la retina", ["other_retinal"]),
        ("Maculopatia miopica", ["other_retinal"]),
        ("Myopic maculopathy", ["other_retinal"]),
        ("Maculopathie myopique", ["other_retinal"]),
        ("Retinopatia miopica", ["other_retinal"]),
        ("Miopia Elevada A/O", []),
        ("Miopia simple", []),
        ("Myopie forte", []),
        ("No Retinopatia", []),
        ("sin retinopatia", []),
        ("without retinopathy", []),
        ("No diabetic retinopathy", []),
        ("sin retinopatia diabetic", []),
        ("No catarata", []),
        ("No glaucoma", []),
        ("No edema macular diabetico", []),
        ("No DMAE", []),
        ("Glaucoma cronico simple, no retinopatia", ["glaucoma"]),
        ("sin patologia", ["normal"]),
        ("sano", ["normal"]),
        (
            "Glaucoma cronico + RDNP severa AO",
            ["glaucoma", "dr", "dr_npdr"],
        ),
        (
            "Glaucoma cronico + catarata",
            ["glaucoma", "cataract"],
        ),
        (
            "Retinopatia diabetica no proliferativa. Hipertension ocular",
            ["ocular_hypertension", "dr", "dr_npdr"],
        ),
        ("Postoperatorio", []),
        ("", []),
    ],
)
def test_map_diagnosis(raw, expected):
    assert map_diagnosis(raw) == expected
