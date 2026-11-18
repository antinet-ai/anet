"use client";

import { createContext, use, useCallback, useEffect, useState } from "react";

export type SourceState<T> = {
	value: T | null;
	value_time: string | null;
	error: string | null;
	error_time: string | null;
};

export type Detection = {
	decision_id: string;
	label: string;
	confidence: number;
	attributes: Record<string, string>;
	frame_time: string;
	frame_size: [number, number] | null;
};

export type PlugValue = { on: boolean; name: string; model: string; watts: number };

export type EnergyValue =
	| { phase: "reference"; held: number; needed: number }
	| {
			phase: "judging";
			label: string;
			confidence: number;
			attributes: Record<string, string>;
			decision_id: string;
	  };

export type HomeState = {
	camera: SourceState<{ width: number; height: number }>;
	detection: SourceState<Detection>;
	plug: SourceState<PlugValue>;
	energy: SourceState<EnergyValue>;
	power_history: [string, number][];
	pending: number;
};

export type DecisionEntry = {
	id: string;
	task: string;
	source: "camera" | "plug";
	time: string;
	label: string;
	attributes: Record<string, string>;
	confidence: number;
	threshold: number;
	to_person: boolean;
	model_version: number;
	model_digest: string;
	detail: { watts_now?: number; window?: number[]; frame_size?: [number, number] };
	explanation: string | null;
	explanation_error: string | null;
	action: "confirm" | "dismiss" | null;
	action_error: string | null;
	has_frame: boolean;
};

type Home = {
	state: HomeState | null;
	decisions: DecisionEntry[] | null;
	agentError: string | null;
	refresh: () => Promise<void>;
};

const HomeContext = createContext<Home>({
	state: null,
	decisions: null,
	agentError: null,
	refresh: async () => {},
});

const POLL_MILLISECONDS = 1000;

async function readJson<T>(path: string): Promise<T> {
	const response = await fetch(path, { cache: "no-store" });
	if (!response.ok) throw new Error(`${path} answered ${response.status}`);
	return (await response.json()) as T;
}

export function HomeProvider({ children }: { children: React.ReactNode }) {
	const [state, setState] = useState<HomeState | null>(null);
	const [decisions, setDecisions] = useState<DecisionEntry[] | null>(null);
	const [agentError, setAgentError] = useState<string | null>(null);

	const refresh = useCallback(async () => {
		try {
			const [nextState, nextDecisions] = await Promise.all([
				readJson<HomeState>("/api/state"),
				readJson<DecisionEntry[]>("/api/decisions"),
			]);
			setState(nextState);
			setDecisions(nextDecisions);
			setAgentError(null);
		} catch {
			setAgentError("The home agent is not answering.");
		}
	}, []);

	useEffect(() => {
		refresh();
		const timer = window.setInterval(refresh, POLL_MILLISECONDS);
		return () => window.clearInterval(timer);
	}, [refresh]);

	return <HomeContext value={{ state, decisions, agentError, refresh }}>{children}</HomeContext>;
}

export const useHome = () => use(HomeContext);

export async function postJson(path: string, body: unknown): Promise<void> {
	const response = await fetch(path, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(body),
	});
	if (!response.ok) {
		const detail = await response.json().catch(() => null);
		throw new Error(detail?.detail ?? `The request failed (${response.status}).`);
	}
}

export function timeAgo(iso: string | null): string {
	if (!iso) return "never";
	const seconds = Math.max(0, Math.round((Date.now() - new Date(iso).getTime()) / 1000));
	if (seconds < 5) return "just now";
	if (seconds < 60) return `${seconds} s ago`;
	const minutes = Math.round(seconds / 60);
	if (minutes < 60) return `${minutes} min ago`;
	return new Date(iso).toLocaleTimeString();
}

export function percent(value: number): string {
	return `${Math.round(value * 100)}%`;
}
