import type { NeoByteAbout } from "./types";
import * as m from "motion/react-m";

export function AboutNeoByte({ data }: { data: NeoByteAbout }) {
  return <m.article className="utility-page about-page" aria-labelledby="about-us-heading" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.26, ease: "easeOut" }}>
    <header className="utility-page-heading">
      <p className="eyebrow">PROJECT INFORMATION</p>
      <h1 id="about-us-heading" tabIndex={-1}>About Us</h1>
      <p>{data.description}</p>
    </header>

    <section className="utility-info-section" aria-labelledby="about-creators-heading">
      <div className="utility-info-heading">
        <p className="section-kicker">PROJECT TEAM</p>
        <h2 id="about-creators-heading">Creators</h2>
      </div>
      <ol className="utility-creators">{data.creators.map((creator) => <li key={creator}>{creator}</li>)}</ol>
    </section>

    <section className="utility-info-section" aria-labelledby="about-project-heading">
      <div className="utility-info-heading">
        <p className="section-kicker">JNNCE · EEE</p>
        <h2 id="about-project-heading">Project details</h2>
      </div>
      <dl className="utility-details">
        <div><dt>Guide</dt><dd>{data.guide}</dd></div>
        <div><dt>Department</dt><dd>{data.department}</dd></div>
        <div><dt>Batch</dt><dd>{data.batch}</dd></div>
      </dl>
    </section>
  </m.article>;
}
