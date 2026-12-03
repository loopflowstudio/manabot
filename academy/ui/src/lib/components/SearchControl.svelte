<script lang="ts">
  import type { SearchConfig } from '$lib/search';

  interface Props {
    value: SearchConfig | null;
    supported: boolean;
    reason?: string | null;
    label?: string;
    disabled?: boolean;
    onChange: (value: SearchConfig | null) => void;
  }
  let { value, supported, reason = null, label = 'Search', disabled = false, onChange }: Props = $props();

  // Hosted Academy policy measurements in experiments/reports/search_sweep.md.
  const quick: SearchConfig = {
    algorithm: 'local_update', belief: 'physical_deal',
    worlds: 16, depth: 12, alpha: 0.02, beta: 1, decision_seconds: 30,
  };
  const presets = [
    { id: 'quick', label: 'Quick', config: quick },
    { id: 'thorough', label: 'Thorough', config: { ...quick, worlds: 128 } },
  ];

  let customMode = $state(false);

  const selectedPreset = $derived.by(() => {
    if (!value) return 'none';
    if (customMode) return 'custom';
    const { worlds, depth, alpha, beta } = value;
    return presets.find(({ config }) => config.worlds === worlds && config.depth === depth
      && config.alpha === alpha && config.beta === beta)?.id ?? 'custom';
  });

  function selectLevel(level: string): void {
    customMode = level === 'custom';
    if (level === 'none') {
      onChange(null);
    } else if (!customMode || !value) {
      const config = presets.find(preset => preset.id === level)?.config ?? quick;
      onChange({ ...config });
    }
  }

  function setBudget(field: 'worlds' | 'depth', event: Event): void {
    const input = event.target as HTMLInputElement;
    if (value) onChange({ ...value, [field]: Number(input.value) });
  }
</script>

<fieldset class="min-w-0 space-y-1.5 border-0 p-0">
  <legend class="type-label mb-1 text-ink-2">{label}</legend>
  <select
    aria-label={label}
    class="w-full rounded border border-line bg-panel px-2.5 py-1.5 text-sm text-ink"
    value={selectedPreset}
    {disabled}
    onchange={(event) => selectLevel(event.currentTarget.value)}
  >
    <option value="none">None (raw policy)</option>
    {#each presets as preset (preset.id)}
      <option value={preset.id} disabled={!supported}>{preset.label} ({preset.config.worlds} rollouts/offer)</option>
    {/each}
    <option value="custom" disabled={!supported}>Custom…</option>
  </select>
  {#if !supported}
    <p class="type-caption text-ink-2">{reason ?? 'This policy does not support Search.'}</p>
  {/if}
  {#if value}
    {#if selectedPreset === 'custom'}
      <div class="flex flex-wrap gap-3">
        <label class="type-caption">Worlds
          <input class="ml-1 w-20 rounded border border-line bg-panel px-2 py-1" aria-label={`${label} worlds`} type="number" min="1" max="1024" step="1" required {disabled} value={value.worlds} onchange={(event) => setBudget('worlds', event)} />
        </label>
        <label class="type-caption">Depth
          <input class="ml-1 w-20 rounded border border-line bg-panel px-2 py-1" aria-label={`${label} depth`} type="number" min="1" max="40" step="1" required {disabled} value={value.depth} onchange={(event) => setBudget('depth', event)} />
        </label>
      </div>
    {/if}
    <p class="type-caption text-ink-2">Total rollouts per decision = {value.worlds} worlds × searched legal offers at depth {value.depth}. Search uses 0 rollouts when the prior floor leaves one offer.</p>
    <p class="type-caption text-ink-2">Uniform belief (physical deal) · α = {value.alpha} · β = {value.beta} · {value.decision_seconds} s per decision. A timeout uses the finished probe or offers a retry.</p>
  {/if}
</fieldset>
