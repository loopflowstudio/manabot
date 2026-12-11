<script lang="ts">
  /**
   * Everything the board knows about one card, typeset: art, name and cost,
   * type line, keywords (granted ones with their source), rules text, where
   * its power and toughness come from, and its state on the battlefield.
   * The floating preview and the docked pane both render this.
   */
  import { artUrl, loadArt } from '$lib/card-art';
  import { cardFace, nameRequest } from '$lib/card-faces.svelte';
  import { counterTerms, labelText, ptProvenance, signed, type InspectSubject } from './inspect';
  import { badgeReading, badgesOf, type Badge } from './badges';
  import Pips from './Pips.svelte';
  import ManaText from './ManaText.svelte';

  interface Props extends InspectSubject {
    castTerms?: string[];
    /** The name of the attacker this permanent blocks. */
    blocks?: string | null;
    /** Possessive name of the player this permanent entered under when control changed (e.g. "your", "Opponent's"). */
    enteredUnder?: string | null;
    /** Art height in px; the docked pane uses a shorter strip. */
    art?: number;
  }

  let { name, text, permanent, card, castTerms = [], blocks = null, enteredUnder = null, art = 128, ability = false }: Props = $props();

  // A known card in hand is its deck entry; anything else may share its name.
  const of = $derived(nameRequest(card, permanent));
  const face = $derived(ability ? null : cardFace(permanent?.copy_of?.name ?? name, of));
  const badges: Badge[] = $derived(permanent ? badgesOf(permanent, face, blocks, enteredUnder) :
    (face?.keywords ?? []).map(keyword => ({ kind: 'ability', label: labelText(keyword), printed: true })));
  // Off the battlefield a card still carries public grants, such as a suspended creature's haste.
  const grants: Badge[] = $derived(permanent ? [] : (card?.effects ?? []).flatMap(effect =>
    (effect.keywords ?? []).map(keyword => ({ kind: 'ability', label: labelText(keyword), granted: true, source: effect.source }) as Badge)));
  const abilities = $derived([...badges, ...grants].filter(badge => badge.kind === 'ability' || badge.kind === 'status'));
  const facts = $derived(badges.filter(badge => badge.kind !== 'ability' && badge.kind !== 'status').map(badgeReading).join(' · '));
  const pt = $derived(permanent ? ptProvenance(permanent, face) : null);
  const printedLoyalty = $derived(permanent?.printed_loyalty ?? card?.printed_loyalty);
  const plain = $derived(!permanent && card?.types.is_creature ? `${card.power}/${card.toughness}` : face?.power != null && !permanent ? `${face.power}/${face.toughness}` : null);
  const url = $derived(ability ? null : artUrl(name, 'art', of));
  let loaded = $state<string | null>(null);
  $effect(() => {
    const requested = url;
    if (requested === null) return;
    let active = true;
    void loadArt(requested, name, of).then(ok => { if (active && ok) loaded = requested; });
    return () => { active = false; };
  });
</script>

<div class="inspect" data-testid="inspect-card">
  {#if url !== null}<div class="art" style:height={`${art}px`} style:background-image={loaded === url ? `url('${url}')` : undefined}></div>{/if}
  <p class="name"><span>{name}</span>{#if face?.cost}<Pips cost={face.cost} size={14} />{/if}</p>
  {#if face?.type_line}<p class="type">{face.type_line}</p>{/if}
  {#if abilities.length}
    <p class="keywords">
      {#each abilities as badge}
        <span class:granted={badge.granted} title={badge.source ?? (badge.printed ? 'Printed' : undefined)}><ManaText text={badge.detail ?? badge.label} size={12} />{#if badge.source}<small>{' · '}{badge.source}</small>{/if}</span>
      {/each}
    </p>
  {/if}
  {#if text}<p class="text" data-testid="card-rules-text"><ManaText text={text} size={14} /></p>{/if}
  {#if printedLoyalty != null}<p class="state">Starting loyalty {printedLoyalty}</p>{/if}
  {#if !permanent}{#each counterTerms(card?.counters) as term (term)}<p class="state">{term}</p>{/each}{/if}
  {#if card?.colors?.length}<p class="state">Colors: {card.colors.join(', ')}</p>{/if}
  {#each castTerms as term}<p class="state">{term}</p>{/each}
  {#if pt}
    <div class="pt" data-testid="pt-provenance">
      <p class="total"><b>{pt.power}/{pt.toughness}</b>{#if permanent?.damage}<span> · {permanent.toughness! - permanent.damage} toughness left after damage</span>{/if}</p>
      {#if pt.parts.length > 1 || (pt.parts.length === 1 && !pt.parts[0].base)}
        <ol>
          {#each pt.parts as part, index (index)}
            <li><span class="amount">{part.base ? `${part.power}/${part.toughness}` : signed(part.power, part.toughness)}</span><span>{part.label}</span></li>
          {/each}
        </ol>
      {/if}
    </div>
  {:else if plain}
    <p class="total"><b>{plain}</b></p>
  {/if}
  {#if facts}<p class="state">{facts}</p>{/if}
</div>

<style>
  .inspect { display: grid; gap: 4px; min-width: 0; }
  .art { border-radius: var(--radius-sm); background: var(--bg-muted) center 28% / cover no-repeat; border: 1px solid var(--border); margin-bottom: 2px; }
  .name { display: flex; justify-content: space-between; align-items: center; gap: 8px; font: 600 20px/28px var(--font-serif); color: var(--text); }
  .type { font: 12px/16px var(--font-sans); color: var(--text-tertiary); }
  .keywords { display: flex; flex-wrap: wrap; gap: 3px; }
  .keywords span {
    font: 600 12px/16px var(--font-sans); padding: 0 6px; border-radius: var(--radius-sm);
    background: var(--bg-muted); color: var(--text);
  }
  .keywords span.granted { background: var(--success-wash); box-shadow: inset 0 0 0 1px var(--gain); }
  .keywords small { font-weight: 400; color: var(--text-secondary); }
  .text { font: 14px/20px var(--font-sans); color: var(--text); white-space: pre-line; }
  .pt { border-top: 1px solid var(--border); padding-top: 4px; display: grid; gap: 2px; }
  .total { font: 12px/16px var(--font-sans); color: var(--text-secondary); }
  .total b { font: 600 14px/20px var(--font-sans); color: var(--text); }
  .pt ol { display: grid; gap: 1px; }
  .pt li { display: flex; gap: 8px; font: 12px/16px var(--font-sans); color: var(--text-secondary); }
  .pt .amount { flex: none; min-width: 44px; font-weight: 600; color: var(--text); }
  .state { font: 12px/16px var(--font-sans); color: var(--text-secondary); border-top: 1px solid var(--border); padding-top: 4px; }
</style>
