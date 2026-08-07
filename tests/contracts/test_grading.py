from __future__ import annotations

import pytest

from dermamap_acnefusion.contracts.grading import (
    ADJUDICATION_GRADER_ID,
    CaseGradeRecord,
    GradingContractViolation,
    consensus_case_grades,
    grade_records_to_csv,
    parse_grade_csv,
)
from dermamap_acnefusion.contracts.ontology import (
    PIHBurden,
    PredominantMorphology,
    ScarType,
    SeverityGrade,
    pih_burden_index,
    severity_grade_index,
)

HEADER = "case_id,grader_id,iga,pih_burden,scar_present,scar_type,predominant_morphology,notes\n"


def test_severity_scale_is_ordinal_and_five_valued() -> None:
    assert [item.value for item in SeverityGrade] == [
        "iga_0_clear",
        "iga_1_almost_clear",
        "iga_2_mild",
        "iga_3_moderate",
        "iga_4_severe",
    ]
    assert severity_grade_index(SeverityGrade.IGA_0_CLEAR) == 0
    assert severity_grade_index(SeverityGrade.IGA_4_SEVERE) == 4
    assert pih_burden_index(PIHBurden.NONE) == 0
    assert pih_burden_index(PIHBurden.SEVERE) == 3


def test_parses_the_documented_clinician_csv() -> None:
    records = parse_grade_csv(
        HEADER + "1,derm_a,3,2,false,,papulopustular,\n" + "2,derm_a,2,1,true,boxcar,comedonal,\n"
    )
    assert len(records) == 2
    assert records[0].iga is SeverityGrade.IGA_3_MODERATE
    assert records[0].pih_burden is PIHBurden.MODERATE
    assert records[1].scar_type is ScarType.BOXCAR
    assert records[1].predominant_morphology is PredominantMorphology.COMEDONAL


def test_csv_roundtrip_is_stable() -> None:
    text = (
        HEADER + "1,derm_a,3,2,false,,papulopustular,\n" + "5,derm_a,NA,,,,,frontal view blurred\n"
    )
    records = parse_grade_csv(text)
    assert parse_grade_csv(grade_records_to_csv(records)) == records


def test_not_assessable_requires_notes_and_empty_grades() -> None:
    with pytest.raises(GradingContractViolation):
        parse_grade_csv(HEADER + "1,derm_a,NA,,,,,\n")
    with pytest.raises(GradingContractViolation):
        parse_grade_csv(HEADER + "1,derm_a,NA,2,,,,blurred\n")


def test_rejects_out_of_range_and_unknown_vocabulary() -> None:
    for row in (
        "1,derm_a,5,2,false,,papulopustular,\n",
        "1,derm_a,-1,2,false,,papulopustular,\n",
        "1,derm_a,3,4,false,,papulopustular,\n",
        "1,derm_a,3,2,false,,not_a_morphology,\n",
        "1,derm_a,3,2,true,not_a_scar,papulopustular,\n",
        "1,derm_a,3,2,maybe,,papulopustular,\n",
    ):
        with pytest.raises(GradingContractViolation):
            parse_grade_csv(HEADER + row)


def test_rejects_wrong_header_and_duplicate_rows() -> None:
    with pytest.raises(GradingContractViolation):
        parse_grade_csv("case_id,grader_id,iga\n1,derm_a,3\n")
    with pytest.raises(GradingContractViolation):
        parse_grade_csv(
            HEADER + "1,derm_a,3,2,false,,papulopustular,\n" + "1,derm_a,2,1,false,,comedonal,\n"
        )


def test_scar_type_requires_scar_present() -> None:
    with pytest.raises(ValueError):
        CaseGradeRecord(
            case_id="1",
            grader_id="derm_a",
            assessable=True,
            iga=SeverityGrade.IGA_2_MILD,
            pih_burden=PIHBurden.MILD,
            scar_present=False,
            scar_type=ScarType.BOXCAR,
            predominant_morphology=PredominantMorphology.MIXED,
        )


def _record(case_id: str, grader: str, grade: SeverityGrade) -> CaseGradeRecord:
    return CaseGradeRecord(
        case_id=case_id,
        grader_id=grader,
        assessable=True,
        iga=grade,
        pih_burden=PIHBurden.MILD,
        scar_present=False,
        scar_type=None,
        predominant_morphology=PredominantMorphology.MIXED,
    )


def test_consensus_keeps_unanimous_and_defers_disagreement() -> None:
    records = [
        _record("1", "derm_a", SeverityGrade.IGA_3_MODERATE),
        _record("1", "derm_b", SeverityGrade.IGA_3_MODERATE),
        _record("2", "derm_a", SeverityGrade.IGA_1_ALMOST_CLEAR),
        _record("2", "derm_b", SeverityGrade.IGA_4_SEVERE),
        _record("3", "derm_a", SeverityGrade.IGA_2_MILD),
    ]
    resolved, needs_adjudication = consensus_case_grades(records)
    assert set(resolved) == {"1", "3"}
    assert needs_adjudication == ("2",)


def test_adjudicated_record_overrides_disagreement() -> None:
    records = [
        _record("2", "derm_a", SeverityGrade.IGA_1_ALMOST_CLEAR),
        _record("2", "derm_b", SeverityGrade.IGA_4_SEVERE),
        _record("2", ADJUDICATION_GRADER_ID, SeverityGrade.IGA_2_MILD),
    ]
    resolved, needs_adjudication = consensus_case_grades(records)
    assert resolved["2"].iga is SeverityGrade.IGA_2_MILD
    assert needs_adjudication == ()


def test_not_assessable_cases_never_become_training_grades() -> None:
    records = parse_grade_csv(HEADER + "7,derm_a,NA,,,,,unusable frame\n")
    resolved, needs_adjudication = consensus_case_grades(records)
    assert resolved == {}
    assert needs_adjudication == ()
