import katex from 'katex';
import { memo, useMemo } from 'react';

/** Renders LaTeX with KaTeX. The visual output is paired with MathML for screen readers. */
export const Tex = memo(function Tex({
  children,
  display = false,
  className,
}: {
  children: string;
  display?: boolean;
  className?: string;
}) {
  const html = useMemo(
    () =>
      katex.renderToString(children, {
        displayMode: display,
        throwOnError: false,
        strict: (code: string) => (code === 'htmlExtension' ? 'ignore' : 'warn'),
        trust: (c) => c.command === '\\htmlData' || c.command === '\\htmlClass',
      }),
    [children, display],
  );
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
});
