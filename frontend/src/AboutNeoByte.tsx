import type { NeoByteAbout } from "./types";
import * as m from "motion/react-m";

export function AboutNeoByte({ data, onBack }: { data: NeoByteAbout; onBack: () => void }) {
  return <m.article className="journey-page about-page" aria-labelledby="about-us-heading" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3, ease: "easeOut" }}>
    <div className="journey-page-heading">
      <button type="button" className="back-link" onClick={onBack}>← Campus start</button>
      <p className="eyebrow">THE PROJECT</p>
      <h1 id="about-us-heading" tabIndex={-1}>About Us</h1>
      <p>{data.description}</p>
    </div>

    <div className="about-grid">
      <section className="about-card" aria-labelledby="about-creators-heading">
        <p className="section-kicker">PROJECT TEAM</p>
        <h2 id="about-creators-heading">Creators</h2>
        <ol className="about-creators">{data.creators.map((creator) => <li key={creator}>{creator}</li>)}</ol>
      </section>

      <section className="about-card about-details" aria-labelledby="about-project-heading">
        <p className="section-kicker">JNNCE · EEE</p>
        <h2 id="about-project-heading">Project details</h2>
        <dl>
          <div><dt>Guide</dt><dd>{data.guide}</dd></div>
          <div><dt>Department</dt><dd>{data.department}</dd></div>
          <div><dt>Batch</dt><dd>{data.batch}</dd></div>
        </dl>
      </section>
    </div>
  </m.article>;
}
