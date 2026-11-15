/**
 * The Antinet mark: a disk with a slanted "a" cut out of it, so the background shows through the "a".
 * Monochrome: inherits currentColor. Keep in sync with public/favicon.svg, public/static/logo*.svg
 * and scripts/og-lib.mjs.
 */
export function LogoMark({ class: cls = 'size-8', label }: { class?: string; label?: string }) {
  return (
    <svg class={cls} viewBox="-100 -100 200 200" role={label ? 'img' : undefined} aria-label={label} aria-hidden={label ? undefined : 'true'} focusable="false">
      <mask id="anet-mark" maskUnits="userSpaceOnUse" x="-100" y="-100" width="200" height="200">
        <circle r="100" fill="#fff" />
        <polyline transform="translate(0,2) rotate(-3.5)" points="-110,-22 58,-22 40.6,29 -64.9,29 -55,0 110,0" fill="none" stroke="#000" stroke-width="11.5" stroke-miterlimit="10" />
      </mask>
      <circle r="100" fill="currentColor" mask="url(#anet-mark)" />
    </svg>
  )
}

/**
 * Mark + lowercase wordmark. The wordmark is the flex baseline and the mark is centred on its
 * 28px line, so the header can baseline-align the nav links with the wordmark.
 */
export function Logo() {
  return (
    <span class="flex shrink-0 items-baseline gap-2 whitespace-nowrap text-fg">
      <LogoMark class="size-7 self-center" />
      <span class="text-lg leading-7 font-semibold tracking-[-0.035em]">
        anet-typed
        {/* vertical-align: middle centres the badge on the wordmark's x-height, whatever the font. */}
        <span
          class="ml-2 inline-block rounded-full border border-line-strong px-[7px] align-middle text-[11px] leading-[17px] font-medium tracking-normal text-muted"
          title="anet-typed is new: expect rough edges, and please report what breaks on GitHub"
        >
          Beta
        </span>
      </span>
    </span>
  )
}
