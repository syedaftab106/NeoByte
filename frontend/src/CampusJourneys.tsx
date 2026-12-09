import { useEffect, useMemo, useState } from "react";
import * as m from "motion/react-m";
import { useReducedMotion } from "motion/react";
import type { ReactNode, RefObject } from "react";
import type { AdmissionsJourneyData, AudienceRole, CampusRecord, EeeJourneyData, PlacementHighlight } from "./types";

const CHECKLIST_STORAGE_KEY = "neobyte-admissions-checklists-v1";
const PLAN_SELECTION_STORAGE_KEY = "neobyte-admissions-selection-v1";

const roleNames: Record<AudienceRole, string> = {
  applicant: "Applicant",
  parent: "Parent or guardian",
  student: "Current student",
};

const roleSuggestions: Record<AudienceRole, string[]> = {
  applicant: ["Which BE programmes are offered for 2026–27?", "What should I prepare before applying?", "How do CET and management fees differ?"],
  parent: ["What costs should we confirm before admission?", "How can I contact the admissions help desk?", "What student support is available?"],
  student: ["What laboratories are available in EEE?", "Who teaches in the EEE department?", "What student forums can I join?"],
};
export interface KioskAdmissionsPlan {
  level: "undergraduate" | "postgraduate";
  programName: string;
  route: string;
  saved: Record<string, string[]>;
}
export const EMPTY_KIOSK_ADMISSIONS_PLAN: KioskAdmissionsPlan = {
  level: "undergraduate", programName: "", route: "", saved: {},
};

function formatDate(date: string | null | undefined): string {
  if (!date) return "Date not provided";
  const parsed = new Date(`${date}T00:00:00`);
  if (Number.isNaN(parsed.getTime())) return date;
  return new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", year: "numeric" }).format(parsed);
}

function sourceFreshness(date: string | null | undefined): "recent" | "recheck" | "unknown" {
  if (!date) return "unknown";
  const timestamp = new Date(`${date}T00:00:00`).getTime();
  if (Number.isNaN(timestamp)) return "unknown";
  const ageDays = (Date.now() - timestamp) / 86_400_000;
  return ageDays > 120 ? "recheck" : "recent";
}

function SourceLink({ record, compact = false, label }: { record: CampusRecord; compact?: boolean; label?: string }) {
  return <a className={compact ? "campus-source campus-source-compact" : "campus-source"} href={record.source} target="_blank" rel="noreferrer">
    {label ?? (compact ? "Official source ↗" : "Open official source ↗")}
  </a>;
}

function SourceStamp({ date, label = "Source snapshot" }: { date: string | null | undefined; label?: string }) {
  const freshness = sourceFreshness(date);
  return <span className={`source-stamp source-stamp-${freshness}`}>
    <span className="source-stamp-dot" aria-hidden="true" />
    {freshness === "recheck" ? "Reconfirm current details" : freshness === "unknown" ? "Date not stated" : `${label} · ${formatDate(date)}`}
  </span>;
}

function RecordCard({ record, eyebrow, action }: { record: CampusRecord; eyebrow?: string; action?: ReactNode }) {
  return <article className="record-card">
    <div className="record-card-top"><span className="record-category">{eyebrow ?? record.category.replaceAll("_", " ")}</span><SourceStamp date={record.data_as_of} /></div>
    <h3>{record.title}</h3>
    <p>{record.content}</p>
    <div className="record-card-footer"><SourceLink record={record} compact />{action}</div>
  </article>;
}

export function CampusLaunchpad({
  audience,
  onAudienceChange,
  onNavigate,
  onAsk,
  onEnterKiosk,
}: {
  audience: AudienceRole | "";
  onAudienceChange: (role: AudienceRole) => void;
  onNavigate: (view: "admissions" | "department") => void;
  onAsk: (question: string) => void;
  onEnterKiosk?: () => void;
}) {
  const prefersReducedMotion = useReducedMotion();
  const suggestions = audience ? roleSuggestions[audience] : ["How do I apply to JNNCE?", "What can I study in Electrical and Electronics Engineering?", "How can I contact the college?"];

  return <div className="campus-home">
    <m.div className="campus-home-heading" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.34, ease: "easeOut" }}>
      <div className="campus-home-copy">
        <p className="eyebrow">NEOBYTE · YOUR CAMPUS COMPANION</p>
        <h1>{audience ? `Welcome, ${roleNames[audience].toLowerCase()}.` : <>A clearer way to<br /><em>find your place here.</em></>}</h1>
        <p className="welcome-description">Start with a guided campus journey, or ask Neo anything. College facts include links to their official sources.</p>
        {onEnterKiosk && <button type="button" className="kiosk-entry-link" onClick={onEnterKiosk}><span aria-hidden="true">▣</span> Open the touch-friendly campus kiosk <span aria-hidden="true">→</span></button>}
      </div>
    </m.div>

    <m.section className="audience-picker" aria-labelledby="audience-heading" initial={{ opacity: 0, y: 8 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: 0.18 }} transition={{ delay: 0.04, duration: 0.3, ease: "easeOut" }}>
      <div><p className="section-kicker">PERSONALIZE YOUR START</p><h2 id="audience-heading">What brings you to JNNCE?</h2></div>
      <div className="audience-options" role="group" aria-label="Choose your campus role">
        {(["applicant", "parent", "student"] as AudienceRole[]).map((role) => <m.button type="button" key={role} aria-pressed={audience === role} className={audience === role ? "audience-option selected" : "audience-option"} onClick={() => onAudienceChange(role)} whileHover={prefersReducedMotion ? undefined : { scale: 1.015 }} whileTap={prefersReducedMotion ? undefined : { scale: 0.98 }} transition={{ duration: 0.14 }}>{roleNames[role]}</m.button>)}
      </div>
    </m.section>

    <m.section className="journey-grid" aria-label="Campus journeys" initial={{ opacity: 0, y: 10 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: 0.14 }} transition={{ delay: 0.06, duration: 0.32, ease: "easeOut" }}>
      <m.button type="button" className="journey-card journey-card-admissions" onClick={() => onNavigate("admissions")} whileHover={prefersReducedMotion ? undefined : { y: -2 }} whileTap={prefersReducedMotion ? undefined : { scale: 0.992 }} transition={{ type: "spring", stiffness: 420, damping: 34 }}>
        <span className="journey-card-top"><span className="journey-index">01</span><span className="journey-arrow" aria-hidden="true">↗</span></span>
        <span className="journey-card-title">Plan your application</span>
        <span className="journey-card-description">Choose your programme and entry route. Build a saved checklist from JNNCE’s published information.</span>
        <span className="journey-card-foot">ADMISSIONS GUIDE <span aria-hidden="true">→</span></span>
      </m.button>
      <m.button type="button" className="journey-card journey-card-department" onClick={() => onNavigate("department")} whileHover={prefersReducedMotion ? undefined : { y: -2 }} whileTap={prefersReducedMotion ? undefined : { scale: 0.992 }} transition={{ type: "spring", stiffness: 420, damping: 34 }}>
        <span className="journey-card-top"><span className="journey-index">02</span><span className="journey-arrow" aria-hidden="true">↗</span></span>
        <span className="journey-card-title">Explore EEE</span>
        <span className="journey-card-description">Meet the department, browse laboratories and research, and explore student strength and placement figures.</span>
        <span className="journey-card-foot">DEPARTMENT EXPLORER <span aria-hidden="true">→</span></span>
      </m.button>
    </m.section>

    <m.section className="suggested-questions" aria-labelledby="suggestion-heading" initial={{ opacity: 0, y: 8 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: 0.12 }} transition={{ delay: 0.08, duration: 0.3, ease: "easeOut" }}>
    <div className="suggested-heading"><div><p className="section-kicker">A GOOD PLACE TO BEGIN</p><h2 id="suggestion-heading">{audience ? `For ${audience === "parent" ? "families" : audience === "student" ? "students" : "applicants"}` : "Ask Neo"}</h2></div><span className="online-indicator"><i /> Ready to help</span></div>
      <div className="suggestion-chips">{suggestions.map((question) => <m.button key={question} type="button" className="suggestion-chip" onClick={() => onAsk(question)} whileHover={prefersReducedMotion ? undefined : { y: -1 }} whileTap={prefersReducedMotion ? undefined : { scale: 0.99 }} transition={{ duration: 0.14 }}>{question}<span aria-hidden="true">↗</span></m.button>)}</div>
    </m.section>
    <p className="campus-home-note">Guides are built from curated JNNCE records. Always confirm time-sensitive requirements with the linked official office or page.</p>
  </div>;
}

export function KioskLaunchpad({
  headingRef,
  audience,
  onAudienceChange,
  onNavigate,
  onAsk,
}: {
  headingRef: RefObject<HTMLHeadingElement | null>;
  audience: AudienceRole | "";
  onAudienceChange: (role: AudienceRole | "") => void;
  onNavigate: (view: "admissions" | "department") => void;
  onAsk: (question: string) => void;
}) {
  const prefersReducedMotion = useReducedMotion();
  const questions = audience ? roleSuggestions[audience] : ["How do I apply to JNNCE?", "Which programmes and departments can I explore?", "What campus facilities are available?"];

  return <div className="kiosk-home">
    <m.section className="kiosk-welcome" aria-labelledby="kiosk-heading" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.32, ease: "easeOut" }}>
      <p className="eyebrow">JNNCE · CAMPUS INFORMATION KIOSK</p>
      <h1 ref={headingRef} id="kiosk-heading" tabIndex={-1}>Welcome. What would you like to find?</h1>
      <p>Choose a quick guide, or ask Neo a question. Official records are linked so you can check the details.</p>
      <div className="kiosk-role-picker" role="group" aria-label="Choose the information most useful to you">
        <span>Show suggestions for</span>
        {(["applicant", "parent", "student"] as AudienceRole[]).map((role) => <button type="button" key={role} aria-pressed={audience === role} className={audience === role ? "selected" : ""} onClick={() => onAudienceChange(audience === role ? "" : role)}>{roleNames[role]}</button>)}
      </div>
    </m.section>

    <m.section className="kiosk-task-grid" aria-label="Campus information guides" initial={{ opacity: 0, y: 8 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: 0.14 }} transition={{ delay: 0.05, duration: 0.3, ease: "easeOut" }}>
      <m.button type="button" className="kiosk-task-card kiosk-task-admissions" onClick={() => onNavigate("admissions")} whileHover={prefersReducedMotion ? undefined : { y: -2 }} whileTap={prefersReducedMotion ? undefined : { scale: 0.992 }} transition={{ type: "spring", stiffness: 420, damping: 34 }}>
        <span className="kiosk-task-number">01 · ADMISSIONS</span><strong>Plan an application</strong>
        <span>Choose a programme and entry route. Review a source-linked checklist and next steps.</span><i aria-hidden="true">→</i>
      </m.button>
      <m.button type="button" className="kiosk-task-card kiosk-task-department" onClick={() => onNavigate("department")} whileHover={prefersReducedMotion ? undefined : { y: -2 }} whileTap={prefersReducedMotion ? undefined : { scale: 0.992 }} transition={{ type: "spring", stiffness: 420, damping: 34 }}>
        <span className="kiosk-task-number">02 · DEPARTMENTS</span><strong>Explore EEE</strong>
        <span>Browse people, laboratories, research and student life from the department records.</span><i aria-hidden="true">→</i>
      </m.button>
    </m.section>

    <m.section className="kiosk-question-starts" aria-labelledby="kiosk-questions-heading" initial={{ opacity: 0, y: 8 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: 0.1 }} transition={{ delay: 0.08, duration: 0.3, ease: "easeOut" }}>
      <div><p className="section-kicker">QUICK QUESTIONS</p><h2 id="kiosk-questions-heading">{audience ? `A few useful questions for ${audience === "parent" ? "families" : audience === "student" ? "students" : "applicants"}` : "Or ask Neo"}</h2></div>
      <div className="kiosk-question-list">{questions.map((question) => <m.button type="button" key={question} onClick={() => onAsk(question)} whileHover={prefersReducedMotion ? undefined : { y: -1 }} whileTap={prefersReducedMotion ? undefined : { scale: 0.99 }} transition={{ duration: 0.14 }}>{question}<span aria-hidden="true">↗</span></m.button>)}</div>
    </m.section>
    <p className="kiosk-privacy-note">This browser will clear kiosk chats, role choices and checklists after 3 minutes without activity, following a 20-second warning. Your questions are still sent to the configured assistant service.</p>
  </div>;
}

function readSavedChecklists(): Record<string, string[]> {
  try {
    const raw = localStorage.getItem(CHECKLIST_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) as unknown : {};
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    return Object.fromEntries(Object.entries(parsed).filter(([, items]) => Array.isArray(items) && items.every((item) => typeof item === "string")));
  } catch {
    return {};
  }
}

function readSavedPlanSelection(): { level: "undergraduate" | "postgraduate"; programName: string; route: string } {
  const fallback = { level: "undergraduate" as const, programName: "", route: "" };
  try {
    const raw = localStorage.getItem(PLAN_SELECTION_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) as Record<string, unknown> : null;
    if (!parsed || (parsed.level !== "undergraduate" && parsed.level !== "postgraduate")) return fallback;
    return {
      level: parsed.level,
      programName: typeof parsed.programName === "string" ? parsed.programName : "",
      route: typeof parsed.route === "string" ? parsed.route : "",
    };
  } catch {
    return fallback;
  }
}

function AdmissionsCheckList({
  data,
  audience,
  onAsk,
  onBack,
  ephemeral = false,
  ephemeralPlan,
  onEphemeralPlanChange,
}: {
  data: { undergraduate: AdmissionsJourneyData; postgraduate: AdmissionsJourneyData };
  audience: AudienceRole | "";
  onAsk: (question: string) => void;
  onBack: () => void;
  ephemeral?: boolean;
  ephemeralPlan?: KioskAdmissionsPlan;
  onEphemeralPlanChange?: (plan: KioskAdmissionsPlan) => void;
}) {
  const [initialSelection] = useState(() => ephemeral ? { level: "undergraduate" as const, programName: "", route: "" } : readSavedPlanSelection());
  const [localLevel, setLocalLevel] = useState<"undergraduate" | "postgraduate">(initialSelection.level);
  const [localProgramName, setLocalProgramName] = useState(initialSelection.programName);
  const [localRoute, setLocalRoute] = useState(initialSelection.route);
  const [localSaved, setLocalSaved] = useState<Record<string, string[]>>(() => ephemeral ? {} : readSavedChecklists());
  const level = ephemeral ? (ephemeralPlan?.level ?? "undergraduate") : localLevel;
  const programName = ephemeral ? (ephemeralPlan?.programName ?? "") : localProgramName;
  const route = ephemeral ? (ephemeralPlan?.route ?? "") : localRoute;
  const saved = ephemeral ? (ephemeralPlan?.saved ?? {}) : localSaved;
  function updatePlan(update: Partial<KioskAdmissionsPlan>) {
    if (ephemeral && ephemeralPlan && onEphemeralPlanChange) onEphemeralPlanChange({ ...ephemeralPlan, ...update });
  }
  function setLevel(value: "undergraduate" | "postgraduate") {
    if (ephemeral) updatePlan({ level: value }); else setLocalLevel(value);
  }
  function setProgramName(value: string) {
    if (ephemeral) updatePlan({ programName: value }); else setLocalProgramName(value);
  }
  function setRoute(value: string) {
    if (ephemeral) updatePlan({ route: value }); else setLocalRoute(value);
  }
  function setSaved(update: (previous: Record<string, string[]>) => Record<string, string[]>) {
    if (ephemeral) updatePlan({ saved: update(saved) }); else setLocalSaved(update);
  }
  const admissions = data[level];
  const records = admissions.records;
  const programs = admissions.programmes;
  const routeOptions = level === "undergraduate"
    ? ["KEA CET", "COMEDK", "Management", "Diploma lateral entry", "SNQ (where applicable)"]
    : ["KEA PGCET", "Management (PGCET / KMAT / eligible test)"];

  useEffect(() => {
    if (programName && !programs.some((program) => program.name === programName)) setProgramName("");
  }, [level, programs, programName]);

  useEffect(() => {
    if (route && !routeOptions.includes(route)) setRoute("");
  }, [level, route, routeOptions.join("|")]);

  useEffect(() => {
    if (!ephemeral) localStorage.setItem(CHECKLIST_STORAGE_KEY, JSON.stringify(saved));
  }, [saved, ephemeral]);

  useEffect(() => {
    if (!ephemeral) localStorage.setItem(PLAN_SELECTION_STORAGE_KEY, JSON.stringify({ level, programName, route }));
  }, [level, programName, route, ephemeral]);

  const checklistId = `${level}|${programName}|${route}`;
  const checked = saved[checklistId] ?? [];
  const selectedProgram = programs.find((program) => program.name === programName);
  const routeEvidence = level === "undergraduate" ? records.eligibility : records.programmes;
  const feeEvidence = level === "undergraduate" ? records.fees : records.programmes;
  const routeChecklistTitle = route ? `Check eligibility for ${route}` : "Choose your entry route";
  const routeChecklistNote = route
    ? "Review the published criteria, then confirm current rules with the relevant authority."
    : "Select the route that applies to you above. Neo will not decide your eligibility.";
  const checklistItems = level === "undergraduate"
    ? [
      { id: "program", title: selectedProgram ? "Confirm the programme and sanctioned intake" : "Choose your programme", note: selectedProgram ? `${selectedProgram.name} · ${selectedProgram.intake} sanctioned seats` : "Select a programme above to build a plan for it.", record: records.programmes },
      { id: "route", title: route ? routeChecklistTitle : "Choose your entry route", note: routeChecklistNote, record: routeEvidence },
      { id: "fees", title: "Review the published fee guidance", note: "Confirm the final amount and payment schedule before paying.", record: feeEvidence },
      { id: "documents", title: "Prepare the listed admission documents", note: "Use this as a preparation list; the office can confirm originals, copies and route-specific items.", record: records.documents },
      { id: "contact", title: "Confirm dates and route-specific requirements", note: "No application deadline is present in the reviewed records. Ask admissions for the current schedule.", record: records.contacts },
    ]
    : [
      { id: "program", title: selectedProgram ? "Confirm the programme and intake" : "Choose your programme", note: selectedProgram ? `${selectedProgram.name} · ${selectedProgram.intake} seats shown on the PG page` : "Select a programme above to build a plan for it.", record: records.programmes },
      { id: "route", title: route ? `Check the ${route} route and eligibility` : "Choose your entry route", note: route ? "Confirm the current entrance-test and degree criteria before applying." : "Select the route that applies to you above. Neo will not decide your eligibility.", record: routeEvidence },
      { id: "fees", title: "Confirm the current fee amount", note: "The 2026–27 PG page marks management tuition as not yet proposed.", record: feeEvidence },
      { id: "documents", title: "Request the current PG document list", note: "The curated PG record does not contain a document checklist; do not rely on a guessed list.", record: null },
      { id: "contact", title: "Confirm deadlines and application steps", note: "Dates are not included in the reviewed records. Contact the admissions office for current details.", record: records.contacts },
    ];
  const progress = Math.round((checked.length / checklistItems.length) * 100);
  const nextTask = checklistItems.find((item) => !checked.includes(item.id));
  const nextTaskSource = nextTask?.record ?? records.contacts;
  const nextTaskSourceLabel = nextTask?.record ? "Open the official source for this step ↗" : "Contact admissions about this step ↗";

  function toggleItem(itemId: string) {
    setSaved((previous) => {
      const current = previous[checklistId] ?? [];
      const next = current.includes(itemId) ? current.filter((value) => value !== itemId) : [...current, itemId];
      return { ...previous, [checklistId]: next };
    });
  }

  function resetChecklist() {
    setSaved((previous) => {
      const next = { ...previous };
      delete next[checklistId];
      return next;
    });
  }

  const greeting = audience === "parent" ? "A family view, with fees and contacts easy to verify." : audience === "student" ? "Helping you find the right next step for a new course." : "A practical, source-linked checklist for your next steps.";

  return <m.div className="journey-page admissions-page" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3, ease: "easeOut" }}>
    <div className="journey-page-heading">
      <button type="button" className="back-link" onClick={onBack}>← Campus start</button>
      <p className="eyebrow">GUIDED JOURNEY · ADMISSIONS</p>
      <h1 tabIndex={-1}>Plan with Neo</h1>
      <p>{greeting} Neo will organize published JNNCE information; it cannot submit an application or confirm your eligibility.</p>
    </div>

    <div className="journey-stepper" aria-label="Application plan status"><span className={`journey-step ${programName ? "complete" : "active"}`}><i>{programName ? "✓" : "1"}</i> Choose programme</span><span className="journey-step-line" /><span className={`journey-step ${route ? "complete" : programName ? "active" : ""}`}><i>{route ? "✓" : "2"}</i> Choose route</span><span className="journey-step-line" /><span className={`journey-step ${checked.length === checklistItems.length ? "complete" : programName && route ? "active" : ""}`}><i>{checked.length === checklistItems.length ? "✓" : "3"}</i> Review checklist</span></div>

    <section className="admissions-selection" aria-label="Programme and route">
      <div className="admissions-level-switch" role="group" aria-label="Study level">
        <button type="button" aria-pressed={level === "undergraduate"} className={level === "undergraduate" ? "selected" : ""} onClick={() => setLevel("undergraduate")}>Undergraduate · B.E.</button>
        <button type="button" aria-pressed={level === "postgraduate"} className={level === "postgraduate" ? "selected" : ""} onClick={() => setLevel("postgraduate")}>Postgraduate</button>
      </div>
      <div className="admissions-fields">
        <label className="field-label">Programme<select value={programName} onChange={(event) => setProgramName(event.target.value)}><option value="">Choose a programme</option>{programs.map((program) => <option key={program.name} value={program.name}>{program.name} · intake {program.intake}</option>)}</select></label>
        <label className="field-label">Applicant route<select value={route} onChange={(event) => setRoute(event.target.value)}><option value="">Choose your entry route</option>{routeOptions.map((option) => <option key={option} value={option}>{option}</option>)}</select></label>
      </div>
      <div className="admissions-context"><span className="context-mark" aria-hidden="true">i</span><p>{level === "undergraduate" ? "CET/COMEDK, management, lateral-entry and SNQ provisions are described in the published UG record. Rules vary by route and current authority notifications." : "The PG page describes KEA PGCET and management seats. MBA and MCA have different criteria; confirm your selected programme with admissions."}</p></div>
    </section>

    <div className="admissions-layout">
      <section className="checklist-panel" aria-labelledby="checklist-heading">
        <div className="panel-heading"><div><p className="section-kicker">YOUR APPLICATION PLAN</p><h2 id="checklist-heading">A checklist you can keep</h2></div><div className="plan-actions"><button type="button" className="subtle-action" onClick={() => window.print()}>Print / Save PDF</button><button type="button" className="subtle-action" onClick={resetChecklist} disabled={!checked.length}>Reset</button></div></div>
        <div className="checklist-progress"><div className="progress-label"><span>{checked.length} of {checklistItems.length} steps marked done</span><span>{progress}%</span></div><div className="progress-track" role="progressbar" aria-label="Checklist steps marked done" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress}><span style={{ width: `${progress}%` }} /></div></div>
        <section className={`next-task-card ${nextTask ? "" : "next-task-complete"}`} aria-live="polite" aria-label="Next application step">
          <div className="next-task-mark" aria-hidden="true">{nextTask ? "→" : "✓"}</div>
          <div className="next-task-copy"><p className="section-kicker">{nextTask ? "YOUR NEXT STEP" : "CHECKLIST REVIEWED"}</p><h3>{nextTask?.title ?? "Before submitting, confirm anything that may have changed."}</h3><p>{nextTask?.note ?? "Your items are marked done on this device. This does not submit an application or verify eligibility; check the latest dates, fees and route requirements with admissions."}</p><SourceLink record={nextTaskSource} compact label={nextTask ? nextTaskSourceLabel : "Open admissions contacts ↗"} /></div>
        </section>
        <ol className="checklist-items">{checklistItems.map((item, index) => {
          const isChecked = checked.includes(item.id);
          const selectionRequired = (item.id === "program" && !programName) || (item.id === "route" && (!programName || !route));
          return <li key={item.id} className={isChecked ? "checklist-item completed" : "checklist-item"}>
            <label className="checklist-label"><input type="checkbox" checked={isChecked} disabled={selectionRequired} onChange={() => toggleItem(item.id)} /><span className="checklist-number">{isChecked ? "✓" : String(index + 1).padStart(2, "0")}</span><span className="checklist-copy"><strong>{item.title}</strong><small>{item.note}</small></span></label>
            {item.record ? <div className="checklist-evidence"><SourceLink record={item.record} compact /><SourceStamp date={item.record.data_as_of} /></div> : <div className="missing-evidence"><span>Not in reviewed records</span><SourceLink record={records.programmes} compact /></div>}
            <details className="checklist-more"><summary>{item.record ? "Read the source summary" : "Why this needs confirmation"}</summary><p>{item.record?.content ?? "The available PG record does not publish a required document list. Contact admissions for the current checklist before preparing or submitting documents."}</p><SourceLink record={item.record ?? records.contacts} compact label={item.record ? "Official source ↗" : "Contact admissions ↗"} /></details>
          </li>;
        })}</ol>
        <p className="saved-note"><span aria-hidden="true">✓</span> {ephemeral ? "This kiosk checklist is temporary and clears when the session ends." : "Saved automatically on this device. You can revisit and revise it any time."}</p>
      </section>

      <aside className="admissions-evidence" aria-label="Official evidence and updates">
        <div className="evidence-title"><p className="section-kicker">WHAT THE RECORDS SAY</p><h2>Evidence at a glance</h2><p>Each item links to the official page used for this guide.</p></div>
        <RecordCard record={records.programmes} eyebrow="PROGRAMME & INTAKE" />
        {level === "undergraduate" && <RecordCard record={records.fees} eyebrow="UG FEE GUIDANCE" />}
        {level === "postgraduate" && <RecordCard record={records.programmes} eyebrow="PG CRITERIA & FEES" />}
        <div className="information-gap"><span className="gap-icon" aria-hidden="true">!</span><div><strong>Details to confirm</strong><p>{level === "undergraduate" ? "The reviewed records do not show an application deadline. Management and authority fees can change; confirm current dates and final payable amounts." : "The reviewed PG record does not list application dates or required documents. Management tuition for 2026–27 is marked not yet proposed."}</p><SourceLink record={records.contacts} compact label="Contact the admissions help desk ↗" /></div></div>
        <button type="button" className="ask-neo-button" onClick={() => onAsk(`Help me understand the ${level === "undergraduate" ? "B.E." : "postgraduate"} application route for ${programName} through ${route}. Explain the official information, costs or criteria, what is missing, and what I should confirm with admissions.`)}>Ask Neo to explain this plan <span aria-hidden="true">↗</span></button>
      </aside>
    </div>
    <p className="data-caveat">Admissions source snapshot · {formatDate(admissions.data_as_of)}. This is a planning aid, not an application, official eligibility decision, or promise of seat availability.</p>
  </m.div>;
}

const departmentTabs = [
  { id: "overview", label: "Overview" },
  { id: "people", label: "People" },
  { id: "facilities", label: "Labs & tools" },
  { id: "research", label: "Research & student life" },
] as const;
type DepartmentTab = typeof departmentTabs[number]["id"];

const categoryByTab: Record<Exclude<DepartmentTab, "overview">, string[]> = {
  people: ["eee_faculty", "eee_technical_staff", "eee_supporting_staff", "eee_faculty_strength", "eee_staff_strength"],
  facilities: ["eee_laboratories", "eee_e_facilities", "eee_software", "eee_library"],
  research: ["eee_research", "eee_workshops", "eee_student_forums", "eee_placements", "eee_journal_papers", "eee_grants", "eee_mou", "eee_books", "eee_services"],
};

function StrengthChart({ data }: { data: EeeJourneyData["summary"]["student_strength"] }) {
  const cohorts = Object.entries(data).sort(([a], [b]) => a.localeCompare(b));
  const maximum = Math.max(1, ...cohorts.map(([, value]) => value.total));
  return <div className="chart-card">
    <div className="chart-heading"><div><p className="section-kicker">STUDENT STRENGTH</p><h3>Students by year</h3></div><div className="chart-legend"><span><i className="legend-boys" /> Boys</span><span><i className="legend-girls" /> Girls</span></div></div>
    <div className="strength-rows">{cohorts.map(([year, count]) => <div className="strength-row" key={year}><span className="strength-year">{year.replace(" Year", "")}</span><div className="strength-bars" aria-label={`${year}: ${count.boys} boys, ${count.girls} girls`}><span className="strength-bar boys" style={{ width: `${(count.boys / maximum) * 100}%` }} /><span className="strength-bar girls" style={{ width: `${(count.girls / maximum) * 100}%` }} /></div><strong>{count.total}</strong></div>)}</div>
    <p className="chart-footnote">Total shown: {cohorts.reduce((sum, [, row]) => sum + row.total, 0)} students · board snapshot</p>
  </div>;
}

function PlacementChart({ data }: { data: EeeJourneyData["summary"]["placements"] }) {
  const years = Object.entries(data).sort(([a], [b]) => a.localeCompare(b));
  const known = years.filter(([, count]) => typeof count === "number") as [string, number][];
  const maximum = Math.max(1, ...known.map(([, count]) => count));
  return <div className="chart-card placement-chart">
    <div className="chart-heading"><div><p className="section-kicker">PLACEMENT COUNTS</p><h3>Years shown on the board</h3></div><span className="board-tag">Department board</span></div>
    <div className="placement-rows">{years.map(([year, count]) => <div className="placement-row" key={year}><span>{year}</span>{typeof count === "number" ? <><div className="placement-track" aria-label={`${count} placements`}><span style={{ width: `${(count / maximum) * 100}%` }} /></div><strong>{count}</strong></> : <span className="placement-missing">No figure displayed</span>}</div>)}</div>
    <p className="chart-footnote">A blank year on the board is shown as missing information, not zero placements.</p>
  </div>;
}

function PlacementHighlightCard({ data, onAsk }: { data: PlacementHighlight; onAsk: (question: string) => void }) {
  const stipend = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 }).format(data.internship_stipend_inr_per_month);
  return <article className="placement-highlight" aria-labelledby="placement-highlight-heading">
    <div className="placement-highlight-heading"><div><p className="section-kicker">RECENT PLACEMENT</p><h2 id="placement-highlight-heading">{data.student_name} · {data.company}</h2></div><span className="board-tag">Batch {data.batch}</span></div>
    <dl className="placement-highlight-facts">
      <div><dt>Selection</dt><dd>{data.selection}</dd></div>
      <div><dt>Internship stipend</dt><dd>₹{stipend} per month</dd></div>
      <div><dt>PPO</dt><dd>{data.ppo}</dd></div>
      <div><dt>USN</dt><dd>{data.usn}</dd></div>
    </dl>
    <div className="placement-highlight-footer"><small>Source: {data.source_label}. No numeric PPO amount is stated on the poster.</small><button type="button" onClick={() => onAsk(`Tell me about Syed Sahil N's EEE department placement at Texas Instruments.`)}>Ask Neo ↗</button></div>
  </article>;
}

function DepartmentExplorer({ data, onAsk, onBack }: { data: EeeJourneyData; onAsk: (question: string) => void; onBack: () => void }) {
  const [tab, setTab] = useState<DepartmentTab>("overview");
  const records = useMemo(() => data.records, [data.records]);
  const title = tab === "overview" ? "A department built around energy, systems and making." : departmentTabs.find((item) => item.id === tab)?.label ?? "Explore EEE";
  const cards = tab === "overview" ? [] : records.filter((record) => categoryByTab[tab].includes(record.category));
  const people = records.filter((record) => ["eee_faculty", "eee_technical_staff", "eee_supporting_staff"].includes(record.category));
  const facilities = records.filter((record) => ["eee_laboratories", "eee_e_facilities", "eee_software"].includes(record.category));
  const research = records.filter((record) => ["eee_research", "eee_student_forums", "eee_grants", "eee_services"].includes(record.category));
  const latest = data.data_as_of ? new Date(`${data.data_as_of}T00:00:00`) : null;
  const ageDays = latest && !Number.isNaN(latest.getTime()) ? (Date.now() - latest.getTime()) / 86_400_000 : 0;

  function recordAsk(record: CampusRecord) {
    onAsk(`Tell me more about ${record.title} in the JNNCE EEE department. Use the available official source and explain any missing details.`);
  }

  return <m.div className="journey-page department-page" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3, ease: "easeOut" }}>
    <div className="journey-page-heading department-heading">
      <button type="button" className="back-link" onClick={() => tab === "overview" ? onBack() : setTab("overview")}>{tab === "overview" ? "← Campus start" : "← Department overview"}</button>
      <p className="eyebrow">DEPARTMENT EXPLORER · EEE</p>
      <div className="department-title-row"><div><h1 tabIndex={-1}>{title}</h1><p>Electrical and Electronics Engineering at Jawaharlal Nehru New College of Engineering, Shivamogga.</p></div><SourceStamp date={data.data_as_of} label="Board data" /></div>
    </div>
    {ageDays > 120 && <div className="freshness-notice" role="note"><span aria-hidden="true">↻</span><p>This department view uses a board snapshot dated {formatDate(data.data_as_of)}. Confirm current staff, placements, facilities and counts with the department.</p></div>}
    <div className="department-tabs" role="group" aria-label="EEE department information">{departmentTabs.map((item) => <button type="button" aria-pressed={tab === item.id} className={tab === item.id ? "selected" : ""} key={item.id} onClick={() => setTab(item.id)}>{item.label}</button>)}</div>

    <section className="department-tab-panel" aria-live="polite">
      {tab === "overview" ? <>
        <div className="department-metrics" aria-label="Department profile figures">
          <div className="metric-card"><span>Established</span><strong>{data.summary.year_of_establishment}</strong><small>Department</small></div>
          <div className="metric-card"><span>Sanctioned intake</span><strong>{data.summary.sanctioned_intake}</strong><small>Seats per intake</small></div>
          <div className="metric-card"><span>Student strength</span><strong>{data.summary.total_student_strength}</strong><small>Across four years</small></div>
          <div className="metric-card"><span>Faculty</span><strong>{data.summary.faculty_count}</strong><small>Listed on the board</small></div>
          <div className="metric-card"><span>Laboratories</span><strong>{data.summary.laboratory_count}</strong><small>Named in the board</small></div>
        </div>
        <div className="department-programme-band"><div><p className="section-kicker">UNDERGRADUATE PROGRAMME</p><h2>{data.programme.title}</h2><p>Four-year B.E. programme · sanctioned intake {data.summary.sanctioned_intake}</p></div><SourceLink record={data.programme} /></div>
        <div className="department-highlights">
          <div className="department-highlights-copy"><p className="section-kicker">DEPARTMENT SNAPSHOT</p><h2>Learn what EEE looks like here</h2><p>The department board names Dr. H.B. Suresh as Head of Department. Browse its teaching spaces, technical staff, forums and research figures below.</p><div className="highlight-actions"><button type="button" onClick={() => setTab("people")}>Meet the people <span>→</span></button><button type="button" onClick={() => setTab("facilities")}>Explore facilities <span>→</span></button></div></div>
          <div className="hod-card"><span className="hod-monogram" aria-hidden="true">HB</span><div><span>HEAD OF DEPARTMENT</span><strong>{data.summary.hod_person_name}</strong><small>Professor &amp; Head, EEE</small></div></div>
        </div>
        <div className="department-chart-grid"><StrengthChart data={data.summary.student_strength} /><PlacementChart data={data.summary.placements} /></div>
        <PlacementHighlightCard data={data.summary.placement_highlight} onAsk={onAsk} />
        <div className="quick-discovery-grid">
          {[{ title: "Labs & tools", text: "Laboratories, e-facilities and software", count: facilities.length, tab: "facilities" as const }, { title: "People", text: "Faculty and technical staff", count: people.length, tab: "people" as const }, { title: "Research & student life", text: "Forums, workshops, grants and services", count: research.length, tab: "research" as const }].map((item) => <button type="button" key={item.tab} className="quick-discovery-card" onClick={() => setTab(item.tab)}><span className="discovery-count">{String(item.count).padStart(2, "0")} records</span><strong>{item.title}</strong><span>{item.text}</span><i aria-hidden="true">↗</i></button>)}
        </div>
      </> : <>
        {tab === "people" && <p className="department-tab-intro">Faculty, technical staff and supporting staff transcribed from the EEE information board.</p>}
        {tab === "facilities" && <p className="department-tab-intro">Explore the learning spaces and tools named on the EEE department board.</p>}
        {tab === "research" && <p className="department-tab-intro">Student forums, research activity, placements and services shown in the department snapshot.</p>}
        {tab === "research" && <PlacementHighlightCard data={data.summary.placement_highlight} onAsk={onAsk} />}
        {tab === "people" && <div className="people-summary"><span><strong>{data.summary.faculty_count}</strong> faculty</span><span><strong>{data.summary.faculty_strength["Professors"] ?? 0}</strong> professors</span><span><strong>{data.summary.faculty_strength["Asst. Professors"] ?? 0}</strong> assistant professors</span></div>}
        <div className="record-grid">{cards.map((record) => <RecordCard key={record.id} record={record} action={<button type="button" className="record-ask" onClick={() => recordAsk(record)}>Ask Neo</button>} />)}</div>
        {cards.length === 0 && <p className="empty-records">No curated records are available in this section yet.</p>}
      </>}
    </section>
    <div className="department-footer"><span>Source snapshot · {formatDate(data.data_as_of)}</span><a href={data.source} target="_blank" rel="noreferrer">Visit official EEE page ↗</a><button type="button" onClick={() => onAsk("Give me a clear overview of the JNNCE Electrical and Electronics Engineering department: its programmes, people, facilities, forums, research, and any data gaps. Use official sources.")}>Ask Neo for a guided overview ↗</button></div>
  </m.div>;
}

export function AdmissionsGuide({
  data,
  audience,
  onAsk,
  onBack,
  ephemeral = false,
  ephemeralPlan,
  onEphemeralPlanChange,
}: {
  data: { undergraduate: AdmissionsJourneyData; postgraduate: AdmissionsJourneyData };
  audience: AudienceRole | "";
  onAsk: (question: string) => void;
  onBack: () => void;
  ephemeral?: boolean;
  ephemeralPlan?: KioskAdmissionsPlan;
  onEphemeralPlanChange?: (plan: KioskAdmissionsPlan) => void;
}) {
  return <AdmissionsCheckList data={data} audience={audience} onAsk={onAsk} onBack={onBack} ephemeral={ephemeral} ephemeralPlan={ephemeralPlan} onEphemeralPlanChange={onEphemeralPlanChange} />;
}

export { DepartmentExplorer };
