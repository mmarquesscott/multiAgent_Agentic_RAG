
from collections import Counter, defaultdict
from pathlib import Path

from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY


def normalise(text):
    return str(text).strip().casefold()


def main():

    report = []

    def log(message=""):
        print(message)
        report.append(str(message))

    canonical_counts = Counter()
    term_mappings = defaultdict(list)
    domains = Counter()
    duplicate_variants = []
    invalid_entries = []

    total_acronyms = 0
    total_variants = 0
    total_related_terms = 0
    ambiguous_count = 0

    for index, entry in enumerate(DOMAIN_TERMINOLOGY):

        canonical = entry.get("canonical_term", "")

        if not isinstance(canonical, str) or not canonical.strip():
            invalid_entries.append(index)
            continue

        canonical_key = normalise(canonical)

        canonical_counts[canonical_key] += 1

        domain = entry.get("domain", "unspecified")
        domains[domain] += 1

        ambiguous = entry.get("ambiguous", False)

        if ambiguous:
            ambiguous_count += 1

        acronyms = entry.get("acronyms", [])
        variants = entry.get("variants", [])
        related = entry.get("related_terms", [])

        total_acronyms += len(acronyms)
        total_variants += len(variants)
        total_related_terms += len(related)

        terms = [canonical, *acronyms, *variants]

        local_counts = Counter(
            normalise(term) for term in terms if term
        )

        for term, count in local_counts.items():
            if count > 1:
                duplicate_variants.append({
                    "canonical": canonical,
                    "term": term,
                    "count": count
                })

        for term in local_counts:

            term_mappings[term].append({
                "canonical": canonical,
                "canonical_key": canonical_key,
                "ambiguous": ambiguous,
                "domain": domain,
                "entry_index": index
            })

    log("=== DOMAIN TERMINOLOGY SUMMARY ===")

    log(f"Total entries: {len(DOMAIN_TERMINOLOGY)}")
    log(f"Unique canonical terms: {len(canonical_counts)}")
    log(f"Explicit acronyms: {total_acronyms}")
    log(f"Variants: {total_variants}")
    log(f"Related terms: {total_related_terms}")
    log(f"Ambiguous entries: {ambiguous_count}")
    log(f"Unique matchable terms: {len(term_mappings)}")
    log(f"Distinct domains: {len(domains)}")
    log(f"Invalid entries: {len(invalid_entries)}")

    log("\n=== TERMINOLOGY BY DOMAIN ===")

    for domain, count in domains.most_common():
        log(f"{domain}: {count}")

    log("\n=== DUPLICATE CANONICAL TERMS ===")

    duplicates = {
        term: count
        for term, count in canonical_counts.items()
        if count > 1
    }

    for term, count in duplicates.items():
        log(f"{term}: {count} entries")

    log(f"Total duplicate canonical terms: {len(duplicates)}")

    log("\n=== DUPLICATE TERMS WITHIN ENTRIES ===")

    for item in duplicate_variants:
        log(
            f"{item['canonical']} | "
            f"{item['term']} | "
            f"Occurrences: {item['count']}"
        )

    log(f"Total internal duplicates: {len(duplicate_variants)}")

    log("\n=== TERMS WITH MULTIPLE CANONICAL MAPPINGS ===")

    multiple_mappings = {}

    for term, mappings in term_mappings.items():

        canonical_set = {
            item["canonical_key"]
            for item in mappings
        }

        if len(canonical_set) > 1:

            multiple_mappings[term] = mappings

            log(f"\nTerm: {term}")

            for item in mappings:
                log(
                    f"  -> {item['canonical']} | "
                    f"Ambiguous: {item['ambiguous']} | "
                    f"Domain: {item['domain']}"
                )

    log(f"\nTotal multiple mappings: {len(multiple_mappings)}")

    log("\n=== CONFLICTING AMBIGUITY SETTINGS ===")

    ambiguity_conflicts = {}

    for term, mappings in term_mappings.items():

        flags = {
            item["ambiguous"]
            for item in mappings
        }

        if len(flags) > 1:

            ambiguity_conflicts[term] = mappings

            log(f"\nTerm: {term}")

            for item in mappings:
                log(
                    f"  -> {item['canonical']} | "
                    f"Ambiguous: {item['ambiguous']} | "
                    f"Entry: {item['entry_index']}"
                )

    log(
        f"\nTotal ambiguity conflicts: "
        f"{len(ambiguity_conflicts)}"
    )

    log("\n=== VALIDATION SUMMARY ===")

    log(f"Invalid entries: {len(invalid_entries)}")
    log(f"Duplicate canonical terms: {len(duplicates)}")
    log(f"Internal duplicates: {len(duplicate_variants)}")
    log(f"Multiple mappings: {len(multiple_mappings)}")
    log(f"Ambiguity conflicts: {len(ambiguity_conflicts)}")

    output_path = Path(
        "data/domain_terminology_validation.txt"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
