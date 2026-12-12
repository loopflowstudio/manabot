<script lang="ts">
  /** A small art crop of a named card, for the stack and the recap; decorative beside its name. Without a name it stays blank. */
  import { artUrl, cardRef, loadArt } from '$lib/card-art';
  import type { CardState, PermanentState } from '$lib/types';

  let { name, object }: { name: string | null; object?: CardState | PermanentState | null } = $props();
  const ref = $derived(cardRef(name, object));
  const url = $derived(ref && artUrl(ref));
  let loaded = $state<string | null>(null);
  $effect(() => {
    const requested = url;
    if (!requested || !ref || name === null) return;
    let active = true;
    void loadArt(requested, ref, name).then(ok => { if (active && ok) loaded = requested; });
    return () => { active = false; };
  });
</script>

<span class="thumb" aria-hidden="true" style:background-image={url !== null && loaded === url ? `url('${url}')` : undefined}></span>

<style>
  .thumb {
    flex: none; width: 26px; height: 36px; border-radius: var(--radius-sm); border: 1px solid var(--border-strong);
    background: var(--bg-muted) center 30% / cover no-repeat;
  }
</style>
