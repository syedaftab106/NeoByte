# NeoByte project review, 17 December 2026

**Release decision.** Local regression checks pass. Hold public release until the student-data, access-control and live-validation items below are resolved.

The review began with a clean working tree on `feature/neobyte-intelligence` at `7699f37`. The remote branch was at the same commit before publication. The source archives, FAISS artifacts, curated records, saved evaluation JSON and user settings were left in place.

## Findings and changes, in priority order

| Priority | Evidence | Change |
| --- | --- | --- |
| 1 · Student privacy | The campus response included an unused student ID. The rewrite prompt used raw history. Asking for an ID or contact could bypass prompt filtering. A narrow ID pattern missed other departments. | Removed the unused ID from the API and UI type. Redacted recognized IDs in chat, rewrites and excerpts, including explicit requests. Kept requested institutional contacts separate from user history. Replaced known student names with temporary per-request labels at the Groq adapter, restoring matching labels locally. Excluded unstructured chunks containing IDs. |
| 1 · Session isolation | Browser regressions reproduced queued questions crossing chats, a stalled request preventing kiosk expiry, and unreadable storage being overwritten. | Cancel outstanding work on conversation changes, ignore late results, keep only completed exchanges in outbound history, bound each message to 2,000 Unicode characters, and run kiosk expiry independently of network activity. Preserve unreadable chat and checklist data and show a save warning. |
| 1 · Unsupported answers | The 2027 and 2028 cutoff questions selected rank or department records. A student reporting question bypassed campus retrieval. CSE intake could select EEE evidence. | Require cutoff evidence matching the requested year, route reporting to campus support, exclude conflicting department boards and prefer current programme intakes. The tested future cutoffs now abstain locally with no citations. |
| 2 · Follow-ups and sources | The old gate recognized 13 of 20 reviewed retrieval follow-ups. The model could change the question even on the standalone route. A long excerpt could exceed the API limit by one character. | All 20 now trigger contextualization. Standalone decisions retain the user's wording. Excerpts respect the 360-character limit. The dashboard checks saved evidence links against the current JNNCE hosts and preserves labeled local evidence. |
| 2 · Backend reliability | Concurrent requests could load several copies of the pipeline and model. Upload checks ran after multipart parsing. Voice chat handled fewer transcription errors than the separate endpoint. | Serialize initialization only. Limit incoming bodies while streaming, keep the 15 MiB audio limit, reject oversized voice-chat questions, suppress rejected inputs in validation responses and reject wildcard CORS configuration. |
| 2 · Voice and accessibility | Whisper had the wrong institutional expansion. Single-clip WAV repair was discarded. A 200-character word could be rejected. The mobile drawer left the composer reachable. | Corrected the speech prompt, WAV repair, splitting, academic years, room numbers and URL handling. Protected recognized personal text from cloud synthesis. Browser fallback requires a voice marked local. The drawer isolates background controls and releases them on desktop. |
| 3 · Operations | The live harness counted manual approval waits, substituted canned evidence and could reuse the last request for a local answer. Docker copied the full frontend tree and ran as root. | Live checks now exercise production prompts, separate review time, clear stale payloads and keep the interactive gate. Docker copies selected frontend inputs, runs under an unprivileged user and uses the preloaded embedding cache offline. |

## Offline verification

The application now looks up creator names and placement relationships in the existing local records. The updated conversation, prompt and browser fixtures use synthetic student names. These changes reduce duplication of personal information in code. The original records and earlier Git history still require a separate distribution review.

The backend used the existing Python 3.14 environment with Hugging Face and Transformers offline, the real cached embedding model and FAISS, and fake provider responses. The archive has 521 vectors of dimension 384. The in-memory index has 583 records after adding 38 EEE, 17 student and parent, and 7 project records.

| Check | Result |
| --- | --- |
| Python | Baseline 140 tests. Final unittest and pytest both passed the same 162 tests. Pytest also reported 81 subtests and one AnyIO deprecation warning. Compilation, Python 3.11 syntax parsing and `pip check` passed. |
| Direct retrieval | Hit@1 35/37, Hit@5 36/37, Hit@10 37/37, selected context 37/37, MRR 0.963. |
| Conversation retrieval | Hit@1 60/65, Hit@5 64/65, Hit@10 65/65, selected context 65/65, MRR 0.964. Both suites matched the committed aggregate results. The 37 direct cases overlap the broader set. |
| Application routing | A local replay using fixture rewrites and simulated generation put the expected records and at least one source into all 65 answerable responses. The other seven cases routed to four clarifications, one abstention and two general answers. These seven are excluded from the retrieval scores. |
| Privacy checks | Of 583 chunks, 12 unstructured chunks contained student IDs. Local summary-prompt checks on the other 571 found no remaining matches for the configured name, ID, phone or email patterns. This measures the filters' own coverage only. |
| Dashboard | 31 Vitest tests, TypeScript and the production build passed. 13 Playwright tests passed in local headless Edge. The Browser plugin was unavailable. Tested both themes at 13 widths from 320 to 1920 pixels, mobile focus, keyboard navigation, kiosk timeout, chat switching, malformed storage, voice controls and evidence. |
| Integration | FastAPI TestClient served the built dashboard and its JS and CSS. Four concurrent first requests returned HTTP 200 with one pipeline, three mock generations and one local abstention. |

The browser check used `http://127.0.0.1:5198/`. Desktop and mobile smoke checks showed no app exceptions or framework overlay. A request for an injected Kaspersky script was blocked during the isolated console check. The final Playwright fixture blocks external HTTP requests and unmocked API calls. No student data was submitted to a live model.

### Latency

The local search comparison used the same in-memory model and index, four queries repeated twice, and the original and changed search functions. Median warm search dropped from **305.6 ms to 141.0 ms** after reusing department detection across candidates. The other ranking fixes were included in this comparison. Across three warm runs, median local speech preprocessing for a synthetic 2,400-character numeric list fell from 1,957.6 ms to 10.6 ms. A 2,100-character campus prose sample went from 11.6 ms to 6.0 ms. Neither sample measures provider or playback latency.

### Live results

**No live model, transcription or synthesis calls were made for this review.** The [historical Phase 01 notes](NEOBYTE-INTELLIGENCE.md) record successful synthetic recall and incomplete identity testing. Their 260–491 second turn times included interactive review. Those logs cannot establish application latency. The new timing logic was tested with a simulated clock. Live rewrite quality, label preservation, generated accuracy, claim-level citation support, microphone input and audible playback remain unverified.

## Before public release

1. **Review student data and distribution.** Eight tracked text files still match institutional ID patterns, including the archives, retrieval inputs and a regression fixture. Production images include some of these files. The public UI still presents team and placement information. Confirm permission, prepare a separate sanitized distribution and rebuild matched artifacts before sharing. Review Git history separately. No original records or history were deleted. A limited current-tree scan found no matches for common key patterns. It did not audit all secrets, history or binaries.
2. **Control access and outbound data.** Add gateway authentication or access restrictions, rate and spending limits, and server timeouts. CORS alone cannot restrict non-browser clients. Voice recordings leave the device before text filtering. Arbitrary names, identifiers, indirectly identifying facts and obfuscated inputs can evade pattern matching. Use synthetic recordings and a clean kiosk profile. Disable cloud voice where personal audio cannot leave the device.
3. **Test the release environment.** Docker and Podman were unavailable. Docker input paths were checked, but Python 3.11 dependencies, image startup, cache ownership, memory limits and readiness still need a trusted local image run. The health route checks process liveness. Long speech answers still incur sequential provider calls. Test real devices, screen readers and browser voice availability.
4. **Close the live evaluation separately.** Review synthetic payloads before any transmission. Measure cold and warm latency by stage, verify unsupported questions and topic changes, and check each generated claim against the displayed evidence. Recheck dated admissions and department records before presenting them as current.
5. **Repository maintenance.** Establish private CI with synthetic fixtures after the data review, pin a tested Python dependency set, and decide licensing and security-reporting policy. The local checkout has no tracked GitHub workflows. Machine-specific model wrappers and the old download-monitor script are outside the active Groq path. The robot, vision and legacy speech modules are placeholders. No hardware integration or remote GitHub settings were verified.
