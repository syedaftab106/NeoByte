import type { Ref } from "react";

type LogoVariant = "full" | "symbol" | "responsive";

interface NeoByteLogoProps {
  variant?: LogoVariant;
  className?: string;
  label?: string;
  decorative?: boolean;
  onClick?: () => void;
  buttonRef?: Ref<HTMLButtonElement>;
}

function BrandArtwork({ variant }: { variant: Exclude<LogoVariant, "responsive"> }) {
  const name = variant === "full" ? "full" : "symbol";
  return <picture className={`neobyte-logo-view neobyte-logo-view-${name}`}>
    <img className="neobyte-logo-image neobyte-logo-image-light" src={`/brand/neobyte-${name}-light.png`} alt="" />
    <img className="neobyte-logo-image neobyte-logo-image-dark" src={`/brand/neobyte-${name}-dark.png`} alt="" />
  </picture>;
}

/** The single source of truth for NeoByte's official, theme-aware brand artwork. */
export function NeoByteLogo({
  variant = "full",
  className = "",
  label,
  decorative = false,
  onClick,
  buttonRef,
}: NeoByteLogoProps) {
  const contents = variant === "responsive"
    ? <><BrandArtwork variant="full" /><BrandArtwork variant="symbol" /></>
    : <BrandArtwork variant={variant} />;

  if (onClick) {
    return <button
      ref={buttonRef}
      type="button"
      className={`neobyte-logo neobyte-logo-interactive ${className}`.trim()}
      aria-label={label ?? "NeoByte AI — Home"}
      onClick={onClick}
    >{contents}</button>;
  }

  return <span
    className={`neobyte-logo ${className}`.trim()}
    role={decorative ? undefined : "img"}
    aria-label={decorative ? undefined : (label ?? "NeoByte")}
    aria-hidden={decorative ? "true" : undefined}
  >{contents}</span>;
}
