/**
 * Icon library — inner SVG markup for a 24×24 viewBox.
 * Rendered by the host inside <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
 * stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">.
 * Labs may use these or pass their own markup.
 */
export const icons = {
  // generic interaction
  hand: '<path d="M8 13V5.5a1.5 1.5 0 0 1 3 0V12"/><path d="M11 11V4.5a1.5 1.5 0 0 1 3 0V12"/><path d="M14 11.5V6a1.5 1.5 0 0 1 3 0v8a6 6 0 0 1-6 6h-1a6 6 0 0 1-5-2.7l-2.6-4a1.5 1.5 0 0 1 2.4-1.8L8 15"/>',
  grab: '<circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/>',
  pan: '<path d="M12 2v20M2 12h20"/><path d="M9 5l3-3 3 3M9 19l3 3 3-3M5 9l-3 3 3 3M19 9l3 3-3 3"/>',
  eraser: '<path d="M20 20H9L4 15a2 2 0 0 1 0-2.8L13.2 3a2 2 0 0 1 2.8 0l4.6 4.6a2 2 0 0 1 0 2.8L11 20"/><path d="M7.5 10.5l6 6"/>',
  brush: '<path d="M18.4 2.6a2 2 0 0 1 2.9 2.9L11 15.8 8.2 13Z"/><path d="M8 13.2c-2 0-3.5 1.5-3.5 3.5 0 1.3-.8 2.3-2 2.8 1.2 1.2 3 1.5 4.6 1.5 2.5 0 4.4-2 4.4-4.4"/>',
  probe: '<circle cx="11" cy="11" r="6"/><path d="M20 20l-4.3-4.3"/><path d="M11 8v6M8 11h6"/>',
  ruler: '<path d="M3 17L17 3l4 4L7 21Z"/><path d="M7 13l2 2M10 10l2 2M13 7l2 2"/>',
  arrow: '<path d="M4 20L20 4"/><path d="M10 4h10v10"/>',
  explode: '<path d="M12 2l1.8 5.2L19 5l-2.2 5.2L22 12l-5.2 1.8L19 19l-5.2-2.2L12 22l-1.8-5.2L5 19l2.2-5.2L2 12l5.2-1.8L5 5l5.2 2.2Z"/>',
  wind: '<path d="M3 8h11a3 3 0 1 0-3-3"/><path d="M3 12h16a3 3 0 1 1-3 3"/><path d="M3 16h8"/>',
  pin: '<path d="M12 17v5"/><path d="M9 3h6l-1 5 4 4H6l4-4Z"/>',
  link: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>',
  // shapes
  circle: '<circle cx="12" cy="12" r="8"/>',
  square: '<rect x="4.5" y="4.5" width="15" height="15" rx="1.5"/>',
  polygon: '<path d="M12 3l8.5 6.2-3.2 10H6.7l-3.2-10Z"/>',
  triangle: '<path d="M12 4l9 16H3Z"/>',
  wall: '<rect x="3" y="9" width="18" height="6" rx="1"/><path d="M8 9v6M13 9v6M18 9v6"/>',
  spring: '<path d="M3 12h3l1.5-5 3 10 3-10 3 10 1.5-5h3"/>',
  rope: '<path d="M4 4c4 2 2 6 6 8s2 6 6 8"/><circle cx="4" cy="4" r="1.5"/><circle cx="18" cy="20" r="1.5"/>',
  hinge: '<circle cx="12" cy="12" r="3"/><path d="M3 21l6.5-6.5M14.5 9.5L21 3"/>',
  motor: '<circle cx="12" cy="12" r="7"/><path d="M12 5a7 7 0 0 1 7 7"/><path d="M19 12l-2-2M19 12l2-2"/>',
  // physics domains
  planet: '<circle cx="12" cy="12" r="5"/><ellipse cx="12" cy="12" rx="10" ry="3.5" transform="rotate(-20 12 12)"/>',
  star: '<path d="M12 3l2.6 5.6 6.1.7-4.5 4.2 1.2 6L12 16.6 6.6 19.5l1.2-6L3.3 9.3l6.1-.7Z"/>',
  orbit: '<circle cx="12" cy="12" r="2.5"/><ellipse cx="12" cy="12" rx="9.5" ry="6"/><circle cx="20.5" cy="9.5" r="1.3"/>',
  plus: '<circle cx="12" cy="12" r="8.5"/><path d="M12 8v8M8 12h8"/>',
  minus: '<circle cx="12" cy="12" r="8.5"/><path d="M8 12h8"/>',
  magnet: '<path d="M6 3v8a6 6 0 0 0 12 0V3"/><path d="M6 7h4M14 7h4"/><path d="M10 3v8a2 2 0 0 0 4 0V3"/>',
  wire: '<circle cx="12" cy="12" r="3.5"/><circle cx="12" cy="12" r="1" fill="currentColor"/><circle cx="12" cy="12" r="8" stroke-dasharray="2 3"/>',
  dipole: '<circle cx="6" cy="12" r="3"/><circle cx="18" cy="12" r="3"/><path d="M9 12h6"/><path d="M6 10.5v3M4.5 12h3M16.5 12h3"/>',
  bolt: '<path d="M13 2L4 14h7l-1 8 9-12h-7Z"/>',
  wave: '<path d="M2 12c2-6 4-6 6 0s4 6 6 0 4-6 6 0"/>',
  source: '<circle cx="12" cy="12" r="2"/><path d="M8 8a5.5 5.5 0 0 0 0 8M16 8a5.5 5.5 0 0 1 0 8"/><path d="M5 5a10 10 0 0 0 0 14M19 5a10 10 0 0 1 0 14"/>',
  lens: '<path d="M12 2c3 3 3 17 0 20-3-3-3-17 0-20Z"/><path d="M2 12h20" stroke-dasharray="2 2"/>',
  slit: '<path d="M12 2v6M12 11v2M12 16v6"/><path d="M4 12h4" /><path d="M16 9l4-2M16 15l4 2"/>',
  droplet: '<path d="M12 2.5s7 7.5 7 12a7 7 0 0 1-14 0c0-4.5 7-12 7-12Z"/>',
  flame: '<path d="M12 22a7 7 0 0 0 7-7c0-4-3-6-4-10-1.5 2-2 3.5-2 5-1.5-1-2.5-2.5-2.5-4.5C7.5 8 5 11 5 15a7 7 0 0 0 7 7Z"/>',
  snow: '<path d="M12 2v20M3.3 7l17.4 10M3.3 17L20.7 7"/><path d="M9.5 4L12 6.5 14.5 4M9.5 20l2.5-2.5 2.5 2.5"/>',
  thermometer: '<path d="M14 14.8V5a2 2 0 0 0-4 0v9.8a4 4 0 1 0 4 0Z"/><path d="M12 9v7"/>',
  piston: '<rect x="4" y="3" width="16" height="18" rx="1"/><path d="M4 10h16"/><path d="M12 10V3" /><path d="M7 14h1M11 16h1M15 13h1M9 18h1"/>',
  atom: '<circle cx="12" cy="12" r="1.6" fill="currentColor"/><ellipse cx="12" cy="12" rx="10" ry="4"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(60 12 12)"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(120 12 12)"/>',
  psi: '<path d="M12 3v18"/><path d="M5 7c0 5 3 7 7 7s7-2 7-7"/><path d="M9 21h6"/>',
  eye: '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/>',
  barrier: '<rect x="10" y="3" width="4" height="18" rx="1"/><path d="M3 12c1.5-3 3-3 4.5 0M16.5 12c1.5-1 3-1 4.5 0"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  rocket: '<path d="M5 15c-1.5 1.5-2 5-2 5s3.5-.5 5-2"/><path d="M14.5 4.5C17 2 21 3 21 3s1 4-1.5 6.5L13 16l-5-5Z"/><path d="M8 11l-3-1 3-3 3 1M13 16l1 3 3-3-1-3"/>',
  lightcone: '<path d="M4 3l16 18M20 3L4 21"/><path d="M12 12V3"/><circle cx="12" cy="12" r="1.5" fill="currentColor"/>',
  pendulum: '<path d="M6 3h12"/><path d="M12 3l4 12"/><circle cx="16.6" cy="17" r="3"/>',
  chaos: '<path d="M12 12c-4-6-9-4-9 0s5 6 9 0 9-6 9 0-5 4-9 0"/>',
  // misc
  heat: '<path d="M8 3c-2 3 2 4 0 7M12 3c-2 3 2 4 0 7M16 3c-2 3 2 4 0 7"/><rect x="4" y="14" width="16" height="6" rx="1.5"/>',
  mechanics: '<circle cx="7" cy="16" r="4"/><rect x="13" y="5" width="8" height="8" rx="1" transform="rotate(15 17 9)"/><path d="M2 21h20"/>',
  gravity: '<circle cx="12" cy="12" r="4"/><path d="M12 2a10 10 0 0 1 10 10M2 12A10 10 0 0 1 12 2" stroke-dasharray="1.5 2.5"/><circle cx="20" cy="17" r="1.6"/>',
  em: '<path d="M12 3c-5 0-5 18 0 18M12 3c5 0 5 18 0 18"/><circle cx="12" cy="12" r="2.5"/><path d="M2 12h3M19 12h3"/>',
  fluid: '<path d="M2 8c3-3 5 3 8 0s5 3 8 0 3-1 4 0"/><path d="M2 13c3-3 5 3 8 0s5 3 8 0 3-1 4 0"/><path d="M2 18c3-3 5 3 8 0s5 3 8 0 3-1 4 0"/>',
  thermo: '<circle cx="6" cy="7" r="1.8"/><circle cx="15" cy="5" r="1.8"/><circle cx="18" cy="14" r="1.8"/><circle cx="9" cy="16" r="1.8"/><path d="M7.5 8l3 2M16.5 6.5l.8 3M16.5 15l-5.5 1M2 21h20"/>',
  relativity: '<path d="M3 21L21 3M3 3l18 18" stroke-dasharray="2 2"/><path d="M12 22V2"/><path d="M8 21c1-6 3-12 6-19"/>',
};

export type IconName = keyof typeof icons;

export function svgIcon(inner: string, size = 20): string {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${inner}</svg>`;
}
