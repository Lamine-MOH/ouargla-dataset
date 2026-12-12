import pytest

from ouargla.ontology import map_diagnosis


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Glaucoma Cronico Simple", ["glaucoma"]),
        ("Glaucoma primario de angulo abierto .", ["glaucoma"]),
        ("Sospecha de glaucoma", ["glaucoma_suspect"]),
        ("Hipertension ocular", ["glaucoma_suspect"]),
        ("HTO", ["glaucoma_suspect"]),
        ("RDP AO", ["dr", "dr_pdr"]),
        ("RDP SEVERA+HV+DR", ["dr", "dr_pdr"]),
        ("RDNP Severa AO", ["dr", "dr_npdr"]),
        ("EMD AO", ["dme"]),
        ("Edema macular diabetico", ["dme", "dr"]),
        ("DMAE seca AO", ["amd"]),
        ("Catarata senil", ["cataract"]),
        ("retina Otros", ["other_retinal"]),
        ("RETINOPATIA", ["other_retinal"]),
        ("ovcr od", ["other_retinal"]),
        ("Hemovitreo", ["other_retinal"]),
        ("Miopia Elevada A/O", ["other_retinal"]),
        ("Oclusion venosa central de la retina", ["other_retinal"]),
        ("Postoperatorio", []),
        ("", []),
    ],
)
def test_map_diagnosis(raw, expected):
    assert map_diagnosis(raw) == expected
