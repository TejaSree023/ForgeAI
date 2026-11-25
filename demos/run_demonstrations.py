from __future__ import annotations

import json
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from core.pipeline import ForgeAIPipeline
from documents.processor import extract_text



def write_hr_documents() -> list[dict[str, str]]:
    directory = ROOT / "hr_assistant"
    directory.mkdir(parents=True, exist_ok=True)
    documents = {
        "leave_policy.txt": (
            "Leave Policy\nFull-time employees receive 18 paid leave days per calendar year. "
            "Leave requests should be submitted at least five working days before the start date. "
            "The employee's manager must approve the request."
        ),
        "attendance_policy.txt": (
            "Attendance Policy\nEmployees begin work at 9:00 AM and finish at 6:00 PM. "
            "A 30-minute break is scheduled during the workday. "
            "Absences should be reported to the employee's manager before 9:00 AM."
        ),
        "holidays.txt": (
            "Public Holidays\nThe company recognizes New Year's Day, Republic Day, "
            "Independence Day, and Diwali as paid holidays. "
            "Other regional holidays require HR approval."
        ),
        "employee_benefits.txt": (
            "Employee Benefits\nEligible employees receive medical insurance coverage, "
            "an annual wellness allowance, and access to the employee assistance program."
        ),
    }
    result = []
    for filename, text in documents.items():
        (directory / filename).write_text(text, encoding="utf-8")
        result.append({"filename": filename, "text": text})
    return result


def write_procurement_documents() -> list[dict[str, str]]:
    directory = ROOT / "procurement_assistant"
    directory.mkdir(parents=True, exist_ok=True)

    inventory = (
        "part_number,description,quantity,location\n"
        "SP-1001,Fuel filter,24,Warehouse A\n"
        "SP-1002,Oil filter,11,Warehouse A\n"
        "SP-2001,Sea water pump seal,6,Warehouse B\n"
        "SP-3001,Navigation display fuse,18,Warehouse C\n"
    )
    (directory / "inventory.csv").write_text(inventory, encoding="utf-8")

    supplier_text = (
        "Approved Suppliers\n"
        "MarineParts Co. supplies filters and can be contacted through procurement@marineparts.example.\n"
        "Dockside Spares Ltd. supplies pump seals and navigation components.\n"
        "This register confirms supplier status only. It does not promise prices or delivery dates."
    )
    supplier_path = directory / "supplier_information.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), supplier_text)
    pdf.save(supplier_path)
    pdf.close()

    policy = (
        "Procurement Policy\n"
        "Parts may be requested only from approved suppliers. "
        "Orders above 50,000 INR require procurement manager approval. "
        "Do not provide delivery commitments unless a supplier's current written confirmation is available."
    )
    (directory / "procurement_policy.txt").write_text(policy, encoding="utf-8")

    return [
        {"filename": "inventory.csv", "text": inventory},
        {"filename": "supplier_information.pdf", "text": supplier_text},
        {"filename": "procurement_policy.txt", "text": policy},
    ]


def run() -> None:
    hr_brief = (
        "Build an HR policy assistant for employees and HR staff that answers leave, "
        "attendance, holidays, and employee benefits questions using only the uploaded policies."
    )
    hr_documents = write_hr_documents()
    hr_result = ForgeAIPipeline(data_dir=str(ROOT / "hr_assistant")).run(
        hr_brief, hr_documents
    )

    procurement_brief = (
        "Build a ship-spares procurement assistant for inventory quantities, part availability, "
        "approved suppliers, and procurement policy. Refuse unsupported prices and delivery commitments."
    )
    procurement_documents = write_procurement_documents()
    procurement_result = ForgeAIPipeline(
        data_dir=str(ROOT / "procurement_assistant")
    ).run(procurement_brief, procurement_documents)

    summary = {
        "hr_assistant": {
            "project_name": hr_result["requirements"]["project_name"],
            "initial_score": hr_result["report"]["initial_score"],
            "final_score": hr_result["report"]["final_score"],
            "test_case_count": len(hr_result["test_cases"]),
            "artifact_dir": hr_result["artifact_dir"],
        },
        "procurement_assistant": {
            "project_name": procurement_result["requirements"]["project_name"],
            "initial_score": procurement_result["report"]["initial_score"],
            "final_score": procurement_result["report"]["final_score"],
            "test_case_count": len(procurement_result["test_cases"]),
            "artifact_dir": procurement_result["artifact_dir"],
        },
    }
    (ROOT / "demonstration_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
