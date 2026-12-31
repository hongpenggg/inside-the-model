import { createBrowserRouter, type RouteObject } from 'react-router';
import { AppShell } from './AppShell';
import { ErrorPage, NotFoundPage } from './pages/ErrorPages';
import { HomePage } from './pages/HomePage';

export const routes: RouteObject[] = [
  {
    path: '/',
    Component: AppShell,
    ErrorBoundary: ErrorPage,
    HydrateFallback: () => null,
    children: [
      { index: true, Component: HomePage },
      {
        path: 'explore',
        lazy: async () => ({ Component: (await import('./pages/ExplorePage')).ExplorePage }),
      },
      {
        path: 'learn',
        lazy: async () => ({ Component: (await import('./pages/LearnPage')).LearnPage }),
      },
      {
        path: 'learn/:topicSlug',
        lazy: async () => ({ Component: (await import('./pages/LessonPage')).LessonPage }),
      },
      {
        path: 'learning-paths',
        lazy: async () => ({ Component: (await import('./pages/LearnPage')).LearnPage }),
      },
      {
        path: 'learning-paths/:pathSlug',
        lazy: async () => ({ Component: (await import('./pages/PathPage')).PathPage }),
      },
      {
        path: 'playground',
        lazy: async () => ({
          Component: (await import('./pages/PlaygroundsPage')).PlaygroundsPage,
        }),
      },
      {
        path: 'playground/:slug',
        lazy: async () => ({ Component: (await import('./pages/PlaygroundPage')).PlaygroundPage }),
      },
      {
        path: 'compare/:slug',
        lazy: async () => ({ Component: (await import('./pages/PlaygroundPage')).PlaygroundPage }),
      },
      {
        path: 'interpretability',
        lazy: async () => ({ Component: (await import('./pages/PlaygroundPage')).PlaygroundPage }),
      },
      {
        path: 'concepts',
        lazy: async () => ({ Component: (await import('./pages/ConceptsPage')).ConceptsPage }),
      },
      {
        path: 'concepts/:conceptSlug',
        lazy: async () => ({ Component: (await import('./pages/ConceptPage')).ConceptPage }),
      },
      {
        path: 'progress',
        lazy: async () => ({ Component: (await import('./pages/ProgressPage')).ProgressPage }),
      },
      {
        path: 'about',
        lazy: async () => ({ Component: (await import('./pages/AboutPage')).AboutPage }),
      },
      { path: '*', Component: NotFoundPage },
    ],
  },
];

export const router = createBrowserRouter(routes);
