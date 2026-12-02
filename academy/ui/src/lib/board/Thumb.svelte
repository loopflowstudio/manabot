<script lang="ts">
  /** A small art crop of a named card, for the stack and the recap; decorative beside its name. Without a name it stays blank. */
  import { artUrl, loadArt } from '$lib/card-art';

  let { name }: { name: string | null } = $props();
  const url = $derived(name === null ? null : artUrl(name));
  let loaded = $state<string | null>(null);
  $effect(() => {
    const requested = url;
    if (requested === null || name === null) return;
    let active = true;
    void loadArt(requested, name).then(ok => { if (active && ok) loaded = requested; });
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
