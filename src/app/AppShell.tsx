import { Menu, Moon, Sun, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Link, NavLink, Outlet, ScrollRestoration, useLocation } from 'react-router';
import { IconButton } from '@/components/ui/Button';
import { MadeBy } from '@/components/ui/MadeBy';
import { cx } from '@/lib/format';
import { themeStore } from '@/lib/progress';
import { useNotices, useStored } from '@/lib/storage';

const NAV = [
  { to: '/explore', label: 'Explore' },
  { to: '/learn', label: 'Learn' },
  { to: '/playground', label: 'Playgrounds' },
  { to: '/compare/transformer-vs-mamba', label: 'Compare' },
  { to: '/concepts', label: 'Concepts' },
];

function ThemeToggle() {
  const theme = useStored(themeStore);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const next = theme === 'dark' ? 'light' : 'dark';
  return (
    <IconButton label={`Switch to ${next} theme`} onClick={() => themeStore.set(next)}>
      {theme === 'dark' ? <Sun size={19} aria-hidden /> : <Moon size={19} aria-hidden />}
    </IconButton>
  );
}

/** Three inputs of different weight joining into one output: the site's recurring picture. */
const Mark = () => (
  <svg viewBox="4 5 24 22" width={26} height={24} aria-hidden fill="none" strokeLinecap="round">
    <path d="M8 9C16 9 16 16 24 16" stroke="var(--input)" strokeWidth={4} />
    <path d="M8 16H24" stroke="var(--input)" strokeWidth={1.5} />
    <path d="M8 23C16 23 16 16 24 16" stroke="var(--input)" strokeWidth={2.5} />
    <circle cx={24} cy={16} r={3.5} fill="var(--output)" />
  </svg>
);

const navClass = ({ isActive }: { isActive: boolean }) =>
  cx(
    'flex min-h-11 items-center rounded-md px-3',
    isActive ? 'font-semibold text-text' : 'text-muted hover:text-text',
  );

function Header() {
  const [open, setOpen] = useState(false);
  const toggle = useRef<HTMLButtonElement>(null);
  // The key changes on every navigation, including one to a page that is already open.
  const { key } = useLocation();
  const [lastKey, setLastKey] = useState(key);
  if (lastKey !== key) {
    setLastKey(key);
    setOpen(false);
  }
  return (
    <header
      className="sticky top-0 z-30 border-b border-line bg-bg"
      onKeyDown={(e) => {
        if (e.key === 'Escape' && open) {
          setOpen(false);
          toggle.current?.focus();
        }
      }}
    >
      <div className="mx-auto flex h-16 max-w-[90rem] items-center gap-2 px-4 sm:px-8">
        <Link
          to="/"
          className="mr-auto flex min-h-11 items-center gap-2.5 text-lg font-bold tracking-tight"
        >
          <Mark /> Inside the Model
        </Link>
        <nav aria-label="Main" className="hidden items-center md:flex">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} className={navClass}>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <ThemeToggle />
        <button
          ref={toggle}
          type="button"
          aria-expanded={open}
          aria-controls="mobile-nav"
          aria-label={open ? 'Close menu' : 'Open menu'}
          onClick={() => setOpen((o) => !o)}
          className="grid size-10 place-items-center rounded-md hover:bg-raised md:hidden"
        >
          {open ? <X size={22} aria-hidden /> : <Menu size={22} aria-hidden />}
        </button>
      </div>
      {open && (
        <nav
          id="mobile-nav"
          aria-label="Main"
          className="border-t border-line px-4 py-2 text-lg md:hidden"
        >
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} className={navClass}>
              {n.label}
            </NavLink>
          ))}
        </nav>
      )}
    </header>
  );
}

function Notices() {
  const { notices, dismiss } = useNotices();
  return (
    <div role="status" className="fixed inset-x-4 bottom-4 z-40 mx-auto max-w-md space-y-2">
      {notices.map((n) => (
        <Notice key={n.id} text={n.text} onDismiss={() => dismiss(n.id)} />
      ))}
    </div>
  );
}
function Notice({ text, onDismiss }: { text: string; onDismiss: () => void }) {
  const dismiss = useRef(onDismiss);
  useEffect(() => {
    const t = setTimeout(() => dismiss.current(), 7000);
    return () => clearTimeout(t);
  }, []);
  return (
    <div className="flex items-center gap-3 rounded-lg border border-line-strong bg-raised py-1 pr-1 pl-4 text-sm">
      <p className="mr-auto">{text}</p>
      <IconButton label="Dismiss" onClick={onDismiss}>
        <X size={16} aria-hidden />
      </IconButton>
    </div>
  );
}

export function AppShell() {
  return (
    <div className="flex min-h-dvh flex-col">
      <a
        href="#main"
        className="sr-only z-50 rounded-md bg-text px-4 py-2 text-bg focus:not-sr-only focus:fixed focus:top-3 focus:left-3"
      >
        Skip to content
      </a>
      <Header />
      <main id="main" tabIndex={-1} className="flex-1 outline-none">
        <Outlet />
      </main>
      <footer className="border-t border-line">
        <div className="mx-auto flex max-w-[90rem] flex-wrap gap-x-8 gap-y-2 px-4 py-8 text-sm text-muted sm:px-8">
          <div className="mr-auto space-y-2">
            <MadeBy />
            <p>Every number on this site is computed in your browser.</p>
          </div>
          <Link to="/progress" className="hover:text-text">
            Your progress
          </Link>
          <Link to="/about" className="hover:text-text">
            About and method
          </Link>
        </div>
      </footer>
      <Notices />
      <ScrollRestoration />
    </div>
  );
}
