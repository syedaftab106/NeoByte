import { Icon } from "./Icon";

export function SidebarUtilities({ aboutActive, onAbout, onPreferences }: {
  aboutActive: boolean;
  onAbout: () => void;
  onPreferences: () => void;
}) {
  return <div className="sidebar-utility-links">
    <button type="button" className="settings-button" aria-label="Preferences" title="Preferences" data-tooltip="Preferences" onClick={onPreferences}>
      <Icon name="settings" /><span>Preferences</span>
    </button>
    <button type="button" className={`settings-button about-nav-button ${aboutActive ? "active" : ""}`} aria-label="About Us" title="About Us" aria-current={aboutActive ? "page" : undefined} onClick={onAbout}>
      <Icon name="info" /><span>About Us</span>
    </button>
  </div>;
}
