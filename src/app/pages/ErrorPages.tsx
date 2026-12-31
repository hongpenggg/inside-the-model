import { isRouteErrorResponse, useRouteError } from 'react-router';
import { Button, ButtonLink } from '@/components/ui/Button';
import { Page, PageHeader, useTitle } from '../page';

export function NotFoundPage() {
  useTitle('Page not found');
  return (
    <Page>
      <PageHeader title="There is no page at this address">
        <p>
          The link may be old, or the address may have a typo. Every topic is listed in Explore.
        </p>
      </PageHeader>
      <ButtonLink to="/explore" variant="primary" size="md">
        Go to Explore
      </ButtonLink>
    </Page>
  );
}

export function ErrorPage() {
  const error = useRouteError();
  useTitle('Page could not load');
  const detail = isRouteErrorResponse(error)
    ? `${error.status} ${error.statusText}`
    : error instanceof Error
      ? error.message
      : 'Unknown error';
  return (
    <Page>
      <PageHeader title="This page could not load">
        <p>
          If the site was just updated, reloading fetches the new version. Your saved experiments
          are not affected.
        </p>
      </PageHeader>
      <Button variant="primary" size="md" onClick={() => window.location.reload()}>
        Reload the page
      </Button>
      <p className="mt-6 font-mono text-sm text-muted">{detail}</p>
    </Page>
  );
}
