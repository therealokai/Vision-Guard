// Inline SVG icons (stroke = currentColor), so no icon library is needed.
import type { ReactNode } from "react";

function I({ children, size = 20 }: { children: ReactNode; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{children}</svg>
  );
}

export const Shield = (p: { size?: number }) => <I {...p}><path d="M12 3l8 3v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6z" /><path d="M9 12l2 2 4-4" /></I>;
export const Scan = (p: { size?: number }) => <I {...p}><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3" /><path d="M4 12h16" /></I>;
export const List = (p: { size?: number }) => <I {...p}><path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01" /></I>;
export const Activity = (p: { size?: number }) => <I {...p}><path d="M22 12h-4l-3 9L9 3l-3 9H2" /></I>;
export const Info = (p: { size?: number }) => <I {...p}><circle cx="12" cy="12" r="9" /><path d="M12 16v-4M12 8h.01" /></I>;
export const Upload = (p: { size?: number }) => <I {...p}><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><path d="M17 8l-5-5-5 5M12 3v12" /></I>;
export const Check = (p: { size?: number }) => <I {...p}><path d="M20 6L9 17l-5-5" /></I>;
export const X = (p: { size?: number }) => <I {...p}><path d="M18 6L6 18M6 6l12 12" /></I>;
export const Alert = (p: { size?: number }) => <I {...p}><path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z" /><path d="M12 9v4M12 17h.01" /></I>;
export const Download = (p: { size?: number }) => <I {...p}><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><path d="M7 10l5 5 5-5M12 15V3" /></I>;
export const Refresh = (p: { size?: number }) => <I {...p}><path d="M21 12a9 9 0 1 1-3-6.7L21 8" /><path d="M21 3v5h-5" /></I>;
export const Menu = (p: { size?: number }) => <I {...p}><path d="M3 6h18M3 12h18M3 18h18" /></I>;
export const Mail = (p: { size?: number }) => <I {...p}><rect x="3" y="5" width="18" height="14" rx="2" /><path d="M3 7l9 6 9-6" /></I>;
export const Cpu = (p: { size?: number }) => <I {...p}><rect x="5" y="5" width="14" height="14" rx="2" /><path d="M9 9h6v6H9zM9 1v4M15 1v4M9 19v4M15 19v4M1 9h4M1 15h4M19 9h4M19 15h4" /></I>;
export const Users = (p: { size?: number }) => <I {...p}><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2" /><circle cx="9" cy="7" r="4" /><path d="M23 21v-2a4 4 0 0 0-3-3.9M16 3.1a4 4 0 0 1 0 7.8" /></I>;
export const Search = (p: { size?: number }) => <I {...p}><circle cx="11" cy="11" r="7" /><path d="M21 21l-4.3-4.3" /></I>;
export const Sun = (p: { size?: number }) => <I {...p}><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></I>;
export const Moon = (p: { size?: number }) => <I {...p}><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" /></I>;
export const Drop = (p: { size?: number }) => <I {...p}><path d="M12 2.7l5.7 5.7a8 8 0 1 1-11.4 0z" /></I>;
