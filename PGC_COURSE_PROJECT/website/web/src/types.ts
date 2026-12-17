// API contract (DESIGN_WEB 12.2 and 13). Fixtures in src/fixtures/ are saved from the live API (S3).
export type Para = { lead: string | null; text: string };
export type Label = { id: string; words: string };
export type Column = { name: string; numeric: boolean; code: boolean };
export type Table = { key: string; columns: Column[]; rows: string[][] };
export type Figure = { data: object[]; layout: object; frames?: object[] };
export type Card = {
  key: string; kind: "card" | "highlight" | "note"; title?: string; label?: Label | null;
  body: Para[]; tables: Table[]; chart?: Figure | null; limits?: string | null;
};
export type NavItem = { to: string | null; title: string; text: string };
export type Home = { doc_title: string; title: string; problem: Para; link: { to: string; text: string }; cards: Card[]; nav: NavItem[] };
export type Lab = { doc_title: string; title: string; intro: string; cards: Card[]; first: Card };
export type Results = { home: Home; lab: Lab };

export type Policy = { id: string; name: string; rule: string };
export type Limits = { jobs: number; servers: number; gpus_per_server: number; job_gpus: number; duration_s: number; user_chars: number; seconds: number };
export type JobIn = { id: string; user: string; arrival: number; ngpu: number; duration: number };
export type SimText = { doc_title: string; site: string; nav: { to: string; text: string }[]; title: string; intro: string; label: Label; words: Record<string, string> };
export type Setup = { text: SimText; policies: Policy[]; limits: Limits; example: JobIn[] };
export type JobRec = {
  id: string; user: string; arrival: number; start: number; end: number; ngpu: number; gpus: number[];
  pred: number; dur: number; wait: number; jct: number;
};
export type SimOut = { n_gpus: number; records: JobRec[]; rejected: { id: string; reason: string }[]; means: { jct: number; wait: number } };
export type SimIn = { servers: number; gpus_per_server: number; policy: string; jobs: JobIn[] };

// v4 (REQUIREMENTS.md)
export type Tab = { id: string; name: string; rule: string; runtime: string; label: Label;
  animation: { key: string; figure: Figure & { frames: { name: string; data: object[] }[] }; times: number[]; captions: string[] } };
export type Schedulers = { doc_title: string; title: string; example: Card; tabs: Tab[]; cards: Card[] };
export type VenusDay = { day: string; vcs: Record<string, number> };
export type VenusRec = { id: string; user: string; arrival: number; start: number; end: number; ngpu: number; gpus: number[]; dur: number; wait: number; jct: number; real_wait: number };
export type VenusOut = { day: string; vc: string; policy: string; n_gpus: number; records: VenusRec[]; rejected: { id: string; ngpu: number }[]; means: { jct: number; wait: number; real_wait: number } };
export type Industry = { doc_title: string; title: string; intro: string; checked: string;
  tools: { key: string; name: string; what: { text: string; url: string }; rows: { topic: string; text: string; url: string | null }[]; ours: string }[] };
