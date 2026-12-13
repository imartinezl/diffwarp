import { defineCollection } from 'astro:content';
import { docsLoader } from '@astrojs/starlight/loaders';
import { docsSchema } from '@astrojs/starlight/schema';

// The pages of the site: the Markdown and MDX files under src/content/docs
export const collections = {
  docs: defineCollection({ loader: docsLoader(), schema: docsSchema() }),
};
