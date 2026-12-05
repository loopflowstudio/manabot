import type { Command, ExperienceFrame, InteractionOffer } from './types';

export type ReplayDecisionSource = 'client' | 'policy';

export interface ReplayDecision {
  ordinal: number;
  viewer: number;
  source: ReplayDecisionSource;
  revision: number;
  prompt_id: number;
  offer_id: number;
  command_id: string;
  presentation_cursor: number;
  frame: ExperienceFrame;
  offer: InteractionOffer;
  command: Command;
}

export interface AddressedReplayDecision extends ReplayDecision {
  address: string;
}
