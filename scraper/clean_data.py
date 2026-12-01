import json
import re

try:
    from .pipeline_io import atomic_write_json
except ImportError:  # Support running this script directly from the project root.
    from pipeline_io import atomic_write_json


INPUT_FILE = "scraper/jnnce_raw_data.json"
OUTPUT_FILE = "scraper/jnnce_clean_data.json"


# Common navigation text found across JNNCE pages
NAVIGATION_ITEMS = {
    "Home",
    "About J N N College of Engineering",
    "About J N N College of  Engineering",
    "Vision and Mission, Quality Policy",
    "Vision & Mission Statements",
    "About N E S - Management",
    "Messages",
    "Message From President, NES",
    "Message From Secretary, NES",
    "Message From Principal, JNNCE",
    "Message From Principal, JN",
    "Message From Dean Academic, JNNCE",
    "Governance",
    "Governing Council Members",
    "JNNCE-Committees-Statutory",
    "JNNCE-Committees-Administration",
    "Administration",
    "Principal",
    "Key Functionaries",
    "Administrative Section",
    "Reports and Downloads",
    "Accreditation and Ranking",
    "JNNCE Green Initiatives",
    "Employee Benefits",
    "College Automation System",
    "Contact Us",
    "Admission",
    "Under Graduate Programme",
    "Post Graduate Programme",
    "Research Programme",
    "Prospectus",
    "Admission Help Desk / Contact",
    "Academics",
    "Departments",
    "Calendar of Events",
    "Professional Bodies",
    "Industry Collaboration & MoU",
    "JNNCE News Letter - Beacon",
    "Facilities",
    "Library and Information Centre",
    "Hostel",
    "Sports",
    "Transport",
    "Medical Centre",
    "JNNCE Staff & Students Co-operative Society",
    "Guest House",
    "Post Office",
    "Canara Bank ( with ATM)",
    "Canteen",
    "Student Support",
    "Scholarships",
    "Mentoring Scheme",
    "Anti Ragging",
    "Exam",
    "Fee Payment",
    "National Service Scheme - NSS",
    "Red Cross Society Cell",
    "Chiranthana Green Tech Center",
    "NPTEL- National Program on Technology Enhanced Learning",
    "Cultural Crew",
    "Student Clubs",
    "Accidental Insurance Scheme",
    "JAMS",
    "Meritorious Awards",
    "CIE & Research Park",
    "Center for Innovation & Entrepreneurship (CIE)",
    "NewGen IEDC",
    "NAINC - NEW AGE INCUBATION NETWORK CENTRE",
    "CART",
    "TBI - Technology Business Incubator",
    "CIE Initiatives",
    "Startups and Development Centers",
    "Research Centre",
    "Research Park",
    "Consultancy",
    "Events/Activities",
    "JJEM",
    "Funding",
    "Training & Placement",
    "Placement",
    "Training",
    "Internship",
    "IQAC",
    "Chairman Message",
    "Members",
    "Calendar",
    "Meeting Proceedings",
    "More",
    "ALUMNI",
    "PHOTO GALLERY",
    "Online Grievance Support System",
    "JNNCE COMMUNITY",
    "JOIN MCA COMMUNITY",
    "Media Coverage",
    "Career Opportunity",
    "NIRF",
    "VTU",
    "NAAC",
    "Virtual Tour 360",
    "IRINS instance"
}


def clean_line(line):
    """Clean unwanted characters and formatting."""

    # Remove broken encoding characters
    line = line.replace("Â", "")
    line = line.replace("â", "")

    # Remove repeated whitespace
    line = re.sub(r"\s+", " ", line)

    return line.strip()


def clean_content(content):

    lines = content.splitlines()

    cleaned = []
    seen = set()

    for line in lines:

        line = clean_line(line)

        if not line:
            continue

        # Remove navigation items
        if line in NAVIGATION_ITEMS:
            continue

        # Remove simple UI symbols
        if line in {"×", "+", "s", "0"}:
            continue

        # Remove duplicate lines
        if line in seen:
            continue

        seen.add(line)
        cleaned.append(line)

    return "\n".join(cleaned)


def main():

    print("Loading raw data...")

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    print(f"Pages loaded: {len(data)}")

    cleaned_pages = []

    for page in data:

        cleaned_content = clean_content(
            page["content"]
        )

        cleaned_pages.append({
            "url": page["url"],
            "title": page["title"],
            "content": cleaned_content,
            "fetch_status": page.get("fetch_status", "available"),
            "fetched_at": page.get("fetched_at"),
            "checked_at": page.get("checked_at"),
            "fetch_error": page.get("fetch_error"),
        })

    atomic_write_json(OUTPUT_FILE, cleaned_pages)

    print("Cleaning completed.")
    print(f"Cleaned pages: {len(cleaned_pages)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
