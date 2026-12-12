/** The studio's own mark: a two-jaw gripper closing on a block. */
export const Mark = ({ size = 28 }: { size?: number }) => (
  <svg width={size} height={size} viewBox="0 0 28 28" fill="none" aria-hidden>
    <rect width="28" height="28" rx="8" fill="var(--primary)" />
    <path d="M14 5.5v4M8 13.5V11a1.5 1.5 0 0 1 1.5-1.5h9A1.5 1.5 0 0 1 20 11v2.5M8 13.5v6M20 13.5v6" stroke="var(--primary-ink)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    <rect x="11" y="15" width="6" height="6" rx="1.2" fill="#3f74d6" />
  </svg>
);
