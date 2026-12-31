/** Mathematical roles. Each has one colour everywhere: diagrams, equations, tensors and controls. */
export type Role = 'input' | 'param' | 'hidden' | 'grad' | 'loss' | 'output';

export type Difficulty = 'foundation' | 'intermediate' | 'advanced';

export interface SymbolDefinition {
  /** Matches \sym{id}{...} in the equation's LaTeX. */
  id: string;
  /** Plain-text name, for screen readers and the symbol list. */
  label: string;
  latex: string;
  meaning: string;
  role?: Role;
  /** Shape or type, e.g. "[sequence, d_k]" or "scalar". */
  shape?: string;
  /** Operation in the section's lab that this symbol corresponds to. */
  operationId?: string;
}

export interface EquationDefinition {
  id: string;
  title: string;
  /** LaTeX. Wrap each selectable part as \sym{symbolId}{latex}. Every sym needs a definition. */
  latex: string;
  explanation: string;
  symbols: SymbolDefinition[];
  /** Optional derivation or expansion, in order. */
  steps?: { latex: string; note: string }[];
}

export type CodeLanguage = 'steps' | 'numpy' | 'pytorch';

export interface CodeSample {
  language: CodeLanguage;
  /**
   * Source text. End a line with "#@operationId" to link it to an operation; the marker is removed
   * before display and copying.
   */
  code: string;
  /** Set when the sample omits something and will not run as shown. */
  note?: string;
}

export type KnowledgeCheck =
  | {
      kind: 'choice';
      id: string;
      question: string;
      options: string[];
      /** Index into options. */
      answer: number;
      explanation: string;
    }
  | {
      kind: 'numeric';
      id: string;
      question: string;
      answer: number;
      tolerance: number;
      explanation: string;
    };

export interface LessonSection {
  id: string;
  title: string;
  /** Prose in the small markup understood by <Prose>: paragraphs, lists, **bold**, `code`, $math$, [text](/link). */
  body: string;
  equations?: EquationDefinition[];
  /** File name (without .lab.tsx) of the lab shown in this section. */
  labId?: string;
  /** Starting configuration for the lab, merged over its defaults. */
  labConfig?: Record<string, unknown>;
  /** Something concrete to try in the lab above. */
  tryThis?: string;
  /** Depth beyond the main line. Collapsed by default. */
  advanced?: string;
}

export interface Reference {
  title: string;
  url: string;
  /** Which claim or section this source supports. */
  note: string;
}

export interface LessonDefinition {
  /** Must match the file name and a catalog entry. */
  slug: string;
  objectives: string[];
  sections: LessonSection[];
  checks: KnowledgeCheck[];
  references?: Reference[];
  /** ISO date. Required for architecture or research topics. */
  lastReviewed?: string;
}

export const CATEGORIES = [
  'Mathematical foundations',
  'Neural networks',
  'Loss functions',
  'Optimization',
  'Transformers',
  'State-space models',
  'Comparison',
  'Interpretability',
] as const;
export type Category = (typeof CATEGORIES)[number];

/** Lightweight topic metadata, loaded eagerly for navigation and search. Lesson bodies load lazily. */
export interface Topic {
  slug: string;
  title: string;
  /** One sentence. */
  summary: string;
  aliases: string[];
  category: Category;
  difficulty: Difficulty;
  /** Set when a lesson file exists. */
  minutes?: number;
  /** Set when a lab for this topic is on a playground page. */
  playground?: { path: string; labId: string };
  /** Topic slugs. */
  prerequisites: string[];
  related: string[];
}

/** A page at its own URL that hosts one or more labs. */
export interface Playground {
  path: string;
  title: string;
  summary: string;
  category: Category;
  labs: { id: string; label: string }[];
}

export interface Concept {
  slug: string;
  title: string;
  /** Two to four sentences of <Prose> markup. */
  definition: string;
  /** Group heading in the concept index and graph. */
  group: string;
  /** Concept slugs that should be understood first. */
  prerequisites: string[];
  related: string[];
  /** Topic slugs that teach it. */
  topics: string[];
}

export interface LearningPath {
  slug: string;
  title: string;
  summary: string;
  outcome: string;
  assumes: string;
  /** Topic slugs in order. */
  topics: string[];
  /** Topic slugs outside the path that its lessons build on. */
  assumesTopics?: string[];
}
