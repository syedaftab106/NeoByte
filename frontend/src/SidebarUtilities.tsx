export function SidebarUtilities({ aboutActive, onAbout, onPreferences }: {
  aboutActive: boolean;
  onAbout: () => void;
  onPreferences: () => void;
}) {
  return <div className="sidebar-utility-links">
    <button type="button" className="settings-button" onClick={onPreferences}>
      <svg aria-hidden="true" viewBox="0 0 24 24" className="icon" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Zm0-5v2m0 14v2m9-9h-2M5 12H3m15.36-6.36-1.42 1.42M7.05 16.95l-1.42 1.42m12.73 0-1.42-1.42M7.05 7.05 5.63 5.63" /></svg><span>Preferences</span>
    </button>
    <button type="button" className={`settings-button about-nav-button ${aboutActive ? "active" : ""}`} aria-current={aboutActive ? "page" : undefined} onClick={onAbout}>
      <span className="campus-nav-index" aria-hidden="true">i</span><span>About Us</span>
    </button>
  </div>;
}
