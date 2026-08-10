## 2024-03-24 - Accessibility improvements for dashboard buttons
**Learning:** Adding `aria-label` to buttons without clear visible text improves screen reader accessibility. The dashboard has many action buttons, some of which only show icons or rely on tooltips which are not always accessible. It is important to ensure all interactive elements have semantic meaning available to assistive technologies.
**Action:** Always verify that buttons have an `aria-label` if their text content isn't fully descriptive on its own, especially for controls triggering background processes.
## YYYY-MM-DD - Empty State Clarity
**Learning:** Empty states in data-heavy applications can feel like dead ends. Adding visual icons (like `icon="💡"`) and formatting key action terms (like **Generate Baseline**) draws the user's eye directly to the required next step, transforming an empty area into an actionable guide.
**Action:** When designing empty states for data panels or missing artifacts, always include a distinct visual icon and bold the exact name of the button the user needs to click next.
