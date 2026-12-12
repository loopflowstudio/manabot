<script lang="ts">
  /** A small art crop of a named card, for the stack and the recap; decorative beside its name. Without a name it stays blank. */
  import { cardArt, cardRef } from '$lib/card-art';
  import type { CardState, PermanentState } from '$lib/types';

  let { name, object }: { name: string | null; object?: CardState | PermanentState | null } = $props();
  const art = $derived(cardArt(cardRef(name, object), name));
</script>

<span class="thumb" aria-hidden="true" style:background-image={$art ? `url('${$art}')` : undefined}></span>

<style>
  .thumb {
    flex: none; width: 26px; height: 36px; border-radius: var(--radius-sm); border: 1px solid var(--border-strong);
    background: var(--bg-muted) center 30% / cover no-repeat;
  }
</style>
