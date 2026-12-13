/**
 * One sidebar per section.
 *
 * The sidebar of the configuration has one group per section of the site (Learn, Guide, ...).
 * A page shows only the group that it belongs to, and its "previous" and "next" links stay
 * inside that group: the sections are reached from the menu at the top.
 */
import { defineRouteMiddleware } from '@astrojs/starlight/route-data';
import type { StarlightRouteData } from '@astrojs/starlight/route-data';

type Entry = StarlightRouteData['sidebar'][number];

const holdsCurrent = (entry: Entry): boolean => (entry.type === 'link' ? entry.isCurrent : entry.entries.some(holdsCurrent));
const links = (entries: Entry[]): string[] => entries.flatMap((entry) => (entry.type === 'link' ? [entry.href] : links(entry.entries)));

export const onRequest = defineRouteMiddleware((context) => {
  const route = context.locals.starlightRoute;
  const section = route.sidebar.find((entry) => entry.type === 'group' && holdsCurrent(entry));
  if (section?.type !== 'group') return;
  route.sidebar = section.entries;
  const inside = new Set(links(section.entries));
  if (route.pagination.prev && !inside.has(route.pagination.prev.href)) route.pagination.prev = undefined;
  if (route.pagination.next && !inside.has(route.pagination.next.href)) route.pagination.next = undefined;
});
