import json

try:
    from .pipeline_io import atomic_write_json
except ImportError:  # Support running this script directly from the project root.
    from pipeline_io import atomic_write_json


INPUT_FILE = "scraper/jnnce_clean_data.json"
OUTPUT_FILE = "scraper/jnnce_categorised_data.json"


def classify_page(url, title):

    url_lower = url.lower().rstrip("/")

    # JNNCE homepage
    if url_lower == "https://jnnce.ac.in/jnndemo":
        return "general_information"

    filename = url_lower.split("/")[-1]

    # Homepage / index
    if filename in ["", "index.php"]:
        return "general_information"

    # Departments
    if filename.startswith("dept") or filename.startswith("depa"):
        return "departments"

    # Admissions
    if filename in [
        "admission.html",
        "admissioncontact.html",
        "feepayment.html",
        "prospectus.html"
    ]:
        return "admissions"

    # Facilities
    if filename in [
        "facility.html",
        "library.html",
        "hostel.html",
        "sports.html",
        "transport.html",
        "mcentre.html",
        "cant.html",
        "guesthouse.html",
        "campuslife.html"
    ]:
        return "facilities"

    # Student support
    if filename in [
        "scholarship.html",
        "mentoring.html",
        "antiragging.html",
        "nss.html",
        "redcross.html",
        "studentclubs.html",
        "culturalcrew.html",
        "meritoriousawards.html",
        "accidentalinsurance.html",
        "alumni.html",
        "grievance.html",
        "jssc.html",
        "eav.html"
    ]:
        return "student_support"

    # Placements
    if filename in [
        "placement.html",
        "training.html",
        "internship.html",
        "jnncecareer.html"
    ]:
        return "placements"

    # Research
    if filename in [
        "research.html",
        "rcentre.html",
        "rpark.html",
        "funding.html",
        "consultaancy.html",
        "cie.html",
        "ciecontact.html",
        "cieinit.html",
        "iif.html",
        "tbi.html",
        "startupsd.html",
        "cart.html",
        "idealab.html",
        "jjem.html",
        "mou.html",
        "nainc.html",
        "newgeniedc.html"
    ]:
        return "research"

    # Academics
    if filename in [
        "ug.html",
        "pg.html",
        "phd.html",
        "exam.html",
        "result.html",
        "nptel.html",
        "cba.html",
        "coe.html"
    ]:
        return "academics"

    # Quality and accreditation
    if filename in [
        "iqac.html",
        "iqacmeepro.html",
        "iqacmembers.html",
        "nirf.html",
        "ranking.html"
    ]:
        return "quality_and_accreditation"

    # Professional bodies
    if filename in [
        "ieee.html",
        "iei.html",
        "iete.html",
        "iste.html",
        "sae.html",
        "csi.html"
    ]:
        return "professional_bodies"

    # Contact
    if filename in [
        "contact.html",
        "contactus.html"
    ]:
        return "contact"

    # General information
    if filename in [
        "aboutjnnce.html",
        "aboutnes.html",
        "vision.html",
        "principal.html",
        "messagefrompresident.html",
        "messagefromprincipal.html",
        "messagefromsecretary.html",
        "keyfunctionaries.html",
        "governingcouncil.html",
        "administrativesection.html",
        "automation.html",
        "downloads.html",
        "empbenefits.html",
        "gallery.html",
        "greenpolicy.html",
        "media.html",
        "news.html",
        "newsletter.html",
        "lens_light.html",
        "pof.html",
        "cc.html",
        "cm.html"
    ]:
        return "general_information"

    return "other"


def main():

    print("Loading cleaned data...")

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        pages = json.load(file)

    categorised_pages = []

    for page in pages:

        # Skip disclaimer page
        if "disclaimer" in page["url"].lower():
            continue

        category = classify_page(
            page["url"],
            page["title"]
        )

        categorised_pages.append({
            "category": category,
            "title": page["title"],
            "url": page["url"],
            "content": page["content"],
            "fetch_status": page.get("fetch_status", "available"),
            "fetched_at": page.get("fetched_at"),
            "checked_at": page.get("checked_at"),
            "fetch_error": page.get("fetch_error"),
        })

    atomic_write_json(OUTPUT_FILE, categorised_pages)

    print("Categorisation completed.")
    print(f"Pages processed: {len(categorised_pages)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
