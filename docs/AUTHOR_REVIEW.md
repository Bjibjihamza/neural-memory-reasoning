# Lab 12.12A: author review before publication

**For both authors.** Nothing is published, declared or licensed yet. Everything marked ☐ needs a decision that only you can make. Proposals are only proposals.

## 1. Checklist

### A. Author details (first page, Zenodo record)
- ☐ Names, spelled as they should appear, and their **order**
- ☐ Affiliation, e-mail address, ORCID (optional)
- ☐ Name of the supervisor or course, if it must appear

### B. Contributions
Write what each author really did. The Git history shows one account only, so it cannot answer this. Both can have a role.

| Role | Hamza Bjibji | Abderrahimane Elbouk |
|---|---|---|
| Idea and research question | ☐ | ☐ |
| Protocol and hypotheses | ☐ | ☐ |
| Code and experiments | ☐ | ☐ |
| Analysis and figures | ☐ | ☐ |
| Writing | ☐ | ☐ |
| Critical reading and approval of the final text | ☐ | ☐ |
| Independent verification (part F) | – | ☐ |

### C. Acknowledgments
- ☐ People to thank, **after asking them**. Or: no acknowledgments
- ☐ Funding, or "no funding"

### D. AI assistance (page 25)
- ☐ The rule of the course on AI assistance, read by both
- ☐ Names and versions of **all** tools used, by both authors
- ☐ Each use in the draft is true, and none is missing: code, running and checking analyses, figures and tables, related work, text
- ☐ The sentence "the authors chose the research question, approved the protocols and the claims, and reviewed the code, the results, the references, and the text". **Keep only the parts that both authors did**
- ☐ The rehearsal record: the paper says that the distractor scores of the rehearsal were not examined, "according to our records". Can you confirm this from memory? If not, keep the neutral sentence

### E. Licenses and access
| Question | Proposal | Hamza | Abderrahimane |
|---|---|---|---|
| Code | MIT | ☐ | ☐ |
| Our models, predictions, text and figures | CC BY 4.0 | ☐ | ☐ |
| bAbI sentences, `paper.bst`, notice of facebook/MemNN | keep their own licenses ([list](../artifact/THIRD_PARTY.md)) | ☐ | ☐ |
| Who uploads to Zenodo, with which account | open | ☐ | ☐ |
| Link in the paper | GitHub and the Zenodo DOI | ☐ | ☐ |

- ☐ Is the course allowed to require, forbid or delay publication?

### F. Independent verification
- ☐ Abderrahimane follows [VERIFY_ON_ANOTHER_COMPUTER.md](VERIFY_ON_ANOTHER_COMPUTER.md) and fills in its result form
- ☐ Both authors read the complete PDF
- ☐ Recommended: one reader outside the project

**Agreement of both authors:** Hamza ☐ date ____  Abderrahimane ☐ date ____

---

## 2. Publication blockers

### Must be solved
| # | Blocker | Who |
|---|---|---|
| 1 | Author details, contributions and acknowledgments are empty | both |
| 2 | The AI statement is a draft, and the course rule is not checked | both |
| 3 | No license is chosen. The GitHub repository is **already public without a license**, so others may read it but have no clear right to reuse it | both |
| 4 | The second author has not verified the package, or read the follow-up protocol. All checks ran on one computer | Abderrahimane |
| 5 | The paper has no public link or DOI. Zenodo can reserve a DOI before publication, so that the PDF can contain it | uploader |
| 6 | After these decisions: update the statements, add `LICENSE`, change the draft notes in `artifact/README.md` and `pyproject.toml`, rebuild the PDF and `code.zip`, run all checks again | next lab |

### Know before deciding
| Point | Detail |
|---|---|
| E-mail address | It is visible in the commits of the public repository. It is not in the package |
| Wording in the paper | "prepared but not yet public" is true for the package. The code itself is already visible on GitHub; the final statement should say so |
| A Zenodo record is permanent | Corrections are new versions; a published record cannot simply be deleted |
| Submission elsewhere | If you plan to submit to a venue, check its rules on anonymity and preprints first |

### Weaknesses, not blockers, already in the paper
Five training seeds; one data split; test questions used in several stages; no public registration; training not repeated.

## 3. Correction made in this step
The paper said until Lab 12.11 that three QA1 test questions also occur in our **validation** split. The editorial review removed this by mistake. It is again in Section 3.1, next to the 13 questions of the training split. Counted again from the data: 13 and 3, 16 different questions of 1,000, none in QA2 or QA3. One caveat about H5 was also put back in the Discussion.

The 31 references without an arXiv link were checked: 30 agree with their DOI record or the page of the publisher (title, year or pages, number of authors). Holm (1979) was not checked online.
