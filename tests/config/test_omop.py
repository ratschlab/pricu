"""OMOP concept links in the concept dictionary (``omop`` object per concept)."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from pricu.config.loader import load_concept_cfg, load_concept_dict
from pricu.config.models import ConceptConfig, OmopConcept, OmopMatch, OmopSource

_LINK = {
    "concept_id": 3027018,
    "vocabulary_id": "LOINC",
    "concept_code": "8867-4",
    "concept_name": "Heart rate",
    "domain_id": "Measurement",
    "match": "exact",
    "source": "pricu-remap",
    "note": "ricu omopid is non-standard",
    "verified_on": "2026-11-20",
    "vocabulary_version": "v5.0 27-FEB-25",
}


# concepts added to those of ricu 0.6.3
_ADDED = """
    abx_ind adh adh_ind admission_id airway amm amyl anti_arrhythm_ind anti_coag_ind
    anti_delir_ind benzdia benzdia_ind blood_prod_ind carevue cf_treat_ind cout cvp
    death_hosp death_icu diur_ind dobu dobu_ind dopa dopa_ind dpap epi epi_ind ethnic
    ffp_ind fluid_ind hep hep_ind hospital_id icd10_diagnosis icd9_diagnosis icp inf_alb_ind
    inf_rbc_ind ins_ind insurance levo levo_ind lip loop_diur loop_diur_ind map_raw
    metavision milrin milrin_ind mpap nonop_pain_ind norepi norepi_ind op_pain_ind
    oth_anti_coag_ind oth_diur_ind oth_sed_ind pain_killer_ind paral_ind patient_id pcwp
    peak peep pf_ratio plat_ind plateau prop prop_ind ps qsofa4 rel_urine_rate sed_ind sofa4
    spap supp_o2_vent svo2 teophyllin teophyllin_ind tv ufilt ufilt_amount ufilt_ind
    urine_rate vasod_ind vent_window ward year ygt
""".split()


class TestOmopConcept:
    def test_parse(self) -> None:
        o = OmopConcept.model_validate(_LINK)
        assert o.match is OmopMatch.EXACT
        assert o.source is OmopSource.PRICU_REMAP
        assert o.verified_on == date(2026, 11, 20)
        assert o.code == "LOINC/8867-4"

    def test_none_match_needs_note_and_no_concept(self) -> None:
        o = OmopConcept.model_validate({"match": "none", "source": "pricu", "note": "no concept"})
        assert o.concept_id is None
        assert o.code is None
        with pytest.raises(ValidationError, match="needs a note"):
            OmopConcept.model_validate({"match": "none", "source": "pricu"})
        with pytest.raises(ValidationError, match="must not carry a concept"):
            OmopConcept.model_validate({**_LINK, "match": "none"})

    @pytest.mark.parametrize("drop", ["concept_id", "vocabulary_id", "concept_code"])
    def test_linked_match_needs_concept(self, drop: str) -> None:
        raw = {k: v for k, v in _LINK.items() if k != drop}
        with pytest.raises(ValidationError, match="needs concept_id"):
            OmopConcept.model_validate(raw)

    def test_rejects_bad_values(self) -> None:
        with pytest.raises(ValidationError):
            OmopConcept.model_validate({**_LINK, "match": "close"})
        with pytest.raises(ValidationError):
            OmopConcept.model_validate({**_LINK, "source": "athena"})
        with pytest.raises(ValidationError):  # typo in a field name
            OmopConcept.model_validate({**_LINK, "concept_nmae": "x"})

    @pytest.mark.parametrize("cid", [True, False, 0, -3027018, 3027018.0, "3027018"])
    def test_concept_id_is_strict_positive_int(self, cid: object) -> None:
        with pytest.raises(ValidationError, match="concept_id"):
            OmopConcept.model_validate({**_LINK, "concept_id": cid})

    @pytest.mark.parametrize(
        "field",
        [
            "vocabulary_id",
            "concept_code",
            "concept_name",
            "domain_id",
            "note",
            "vocabulary_version",
        ],
    )
    @pytest.mark.parametrize("blank", ["", "   ", "\t"])
    def test_rejects_blank_text(self, field: str, blank: str) -> None:
        with pytest.raises(ValidationError, match="must not be blank"):
            OmopConcept.model_validate({**_LINK, field: blank})

    @pytest.mark.parametrize("field", ["vocabulary_id", "concept_code"])
    def test_rejects_padded_code_parts(self, field: str) -> None:
        with pytest.raises(ValidationError, match="whitespace"):
            OmopConcept.model_validate({**_LINK, field: f" {_LINK[field]}"})

    def test_bool_id_with_empty_code_is_rejected(self) -> None:
        # must not validate as id 1 and export the code ``LOINC/``
        with pytest.raises(ValidationError) as exc:
            OmopConcept.model_validate({**_LINK, "concept_id": True, "concept_code": ""})
        failed = {err["loc"][0] for err in exc.value.errors()}
        assert failed == {"concept_id", "concept_code"}
        with pytest.raises(ValidationError):
            ConceptConfig.model_validate(
                {"name": "x", "description": "x", "omop": {**_LINK, "concept_id": True}}
            )

    def test_on_concept_config(self) -> None:
        cfg = ConceptConfig.model_validate(
            {"name": "hr", "description": "heart rate", "omopid": 4239408, "omop": _LINK}
        )
        assert cfg.omopid == 4239408  # ricu's id stays for provenance
        assert cfg.omop is not None and cfg.omop.concept_id == 3027018
        assert ConceptConfig.model_validate({"name": "x", "description": "x"}).omop is None


class TestBundledDictionary:
    """Holds for any bundled dictionary, with or without OMOP links."""

    def test_links_are_complete(self) -> None:
        for name, cfg in load_concept_dict().items():
            o = cfg.omop
            if o is None:
                continue
            assert o.verified_on is not None, name
            assert o.vocabulary_version, name
            if o.match is not OmopMatch.NONE:
                assert o.concept_name and o.domain_id, name

    def test_added_concepts_have_an_entry(self) -> None:
        d = load_concept_dict()
        assert [n for n in _ADDED if d[n].omop is None] == []

    def test_loose_links_are_no_parents(self) -> None:
        # broader or different content than the linked concept, so MEDS must not list it as parent
        d = load_concept_dict()
        loose = ("anti_coag_ind", "oth_anti_coag_ind", "anti_delir_ind", "cf_treat_ind", "ufilt")
        for name in loose:
            o = d[name].omop
            assert o is not None and o.match is OmopMatch.RELATED, name

    def test_remaps_keep_ricu_id(self) -> None:
        for name, cfg in load_concept_dict().items():
            if cfg.omop is not None and cfg.omop.source is OmopSource.PRICU_REMAP:
                assert cfg.omopid is not None, name
                assert cfg.omopid != cfg.omop.concept_id, name

    def test_leukocyte_percentages_link_fractions(self) -> None:
        # pricu reports percent of leukocytes: a count concept must not be a parent
        d = load_concept_dict()
        if not any(c.omop is not None for c in d.values()):
            pytest.skip("dictionary carries no omop links")
        for name in ("basos", "bnd", "eos", "lymph", "neut"):
            cfg = d[name]
            units = [cfg.unit] if isinstance(cfg.unit, str) else cfg.unit
            assert units and units[0] == "%", name
            o = cfg.omop
            assert o is not None and o.match is OmopMatch.EXACT, name
            assert o.concept_name and o.concept_name.endswith("/100 leukocytes in Blood"), name

    def test_exposed_by_load_concept_cfg(self) -> None:
        d = load_concept_dict()
        names = [n for n, c in d.items() if c.omop is not None]
        if not names:
            pytest.skip("dictionary carries no omop links")
        assert load_concept_cfg(names[0]).omop == d[names[0]].omop
