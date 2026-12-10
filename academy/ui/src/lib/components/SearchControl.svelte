<script lang="ts">
  import { DEFAULT_PRIOR_FLOOR, MAX_SEARCH_WORLDS, type SearchConfig } from '$lib/search';

  interface Props {
    value: SearchConfig | null;
    supported: boolean;
    reason?: string | null;
    label?: string;
    disabled?: boolean;
    onChange: (value: SearchConfig | null) => void;
  }
  let { value, supported, reason = null, label = 'Search', disabled = false, onChange }: Props = $props();

  // Budgets: experiments/reports/search_sweep.md; beta: search_beta_and_heuristic.md.
  const quick: SearchConfig = {
    algorithm: 'local_update', belief: 'physical_deal',
    worlds: 16, depth: 12, alpha: 0.02, beta: 0.02, decision_seconds: 30,
    prior_floor: DEFAULT_PRIOR_FLOOR,
  };
  const presets = [
    { id: 'quick', label: 'Quick', config: quick },
    { id: 'thorough', label: 'Thorough', config: { ...quick, worlds: 128 } },
  ];

  let customMode = $state(false);

  const selectedPreset = $derived.by(() => {
    if (!value) return 'none';
    if (customMode) return 'custom';
    const { worlds, depth, alpha, beta, prior_floor, decision_seconds } = value;
    return presets.find(({ config }) => config.worlds === worlds && config.depth === depth
      && config.alpha === alpha && config.beta === beta && config.prior_floor === prior_floor
      && config.decision_seconds === decision_seconds)?.id ?? 'custom';
  });

  const budget = $derived(value?.rollouts ?? value?.worlds ?? quick.worlds);
  const perDecision = $derived(value?.rollouts != null);

  function selectLevel(level: string): void {
    customMode = level === 'custom';
    if (level === 'none') {
      onChange(null);
    } else if (!customMode || !value) {
      const config = presets.find(preset => preset.id === level)?.config ?? quick;
      onChange({ ...config });
    }
  }

  function setRollouts(count: number, total: boolean): void {
    if (!value) return;
    onChange(total
      ? { ...value, worlds: null, rollouts: count }
      : { ...value, worlds: Math.min(count, MAX_SEARCH_WORLDS), rollouts: null });
  }

  const customFields = [
    { name: 'Depth', key: 'depth', min: 1, max: 40, step: 1 },
    { name: 'Prior floor', key: 'prior_floor', min: 0, max: 1, step: 'any' },
    { name: 'Alpha', key: 'alpha', min: 0, step: 'any' },
    { name: 'Beta', key: 'beta', min: 0, step: 'any' },
  ] as const;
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
        <label class="type-caption">Rollouts
          <input class="ml-1 w-24 rounded border border-line bg-panel px-2 py-1" aria-label={`${label} rollouts`} type="number" min="1" max={perDecision ? Number.MAX_SAFE_INTEGER : MAX_SEARCH_WORLDS} step="1" required {disabled} value={budget} onchange={({currentTarget}) => {
            if (currentTarget.validity.valid) setRollouts(currentTarget.valueAsNumber, perDecision);
          }} />
        </label>
        <select class="rounded border border-line bg-panel px-2 py-1" aria-label={`${label} rollout unit`} {disabled} value={perDecision ? 'decision' : 'offer'} onchange={({currentTarget}) => setRollouts(budget, currentTarget.value === 'decision')}>
          <option value="offer">per searched offer</option>
          <option value="decision">per decision</option>
        </select>
        {#each customFields as field (field.key)}
          <label class="type-caption">{field.name}
            <input class="ml-1 w-20 rounded border border-line bg-panel px-2 py-1" aria-label={`${label} ${field.name.toLowerCase()}`} type="number" min={field.min} max={'max' in field ? field.max : undefined} step={field.step} required {disabled} value={value[field.key]} onchange={({currentTarget}) => {
              if (value && currentTarget.validity.valid && (field.key !== 'beta' || currentTarget.valueAsNumber > 0)) {
                onChange({ ...value, [field.key]: currentTarget.valueAsNumber });
              }
            }} />
          </label>
        {/each}
      </div>
    {/if}
    <p class="type-caption text-ink-2">
      {#if perDecision}
        Target {budget} rollouts per decision at depth {value.depth}, rounded up to give each searched offer the same number.
      {:else}
        {budget} rollouts per searched offer at depth {value.depth}.
      {/if}
      Search uses 0 rollouts when the prior floor ({value.prior_floor}) leaves one offer.
    </p>
    <p class="type-caption text-ink-2">Uniform belief (physical deal) · α = {value.alpha} · β = {value.beta} · {value.decision_seconds} s per decision. A timeout uses the finished probe or offers a retry.</p>
  {/if}
</fieldset>
