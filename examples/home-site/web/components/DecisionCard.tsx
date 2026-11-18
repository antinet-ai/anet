"use client";

import { faCamera, faPlug } from "@fortawesome/free-solid-svg-icons";
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome";
import { useState } from "react";
import { Button } from "@/ui/Button";
import { Card } from "@/ui/Card";
import { BoxOverlay, boxesFrom } from "./CameraView";
import { PowerChart } from "./PowerChart";
import { type DecisionEntry, percent, postJson, timeAgo, useHome } from "./useHome";

function headline(decision: DecisionEntry): string {
	if (decision.source === "camera") {
		if (decision.label === "nothing") return "Nothing in view";
		const objects = decision.attributes.objects ?? decision.label;
		return objects
			.split(",")
			.map((entry) => {
				const [label, count] = entry.split(":");
				return `${count} ${label.replaceAll("-", " ")}`;
			})
			.join(", ");
	}
	return decision.label === "real" ? "Unusual power pattern" : "Power pattern as usual";
}

/** Confidence the same way everywhere: a bar and its percent. */
export function Confidence({ value, threshold }: { value: number; threshold?: number }) {
	return (
		<div className="flex gap-2 items-center">
			<div className="overflow-hidden relative w-20 h-1.5 rounded-full bg-gray-4">
				<div className="absolute inset-y-0 left-0 rounded-full bg-gray-12" style={{ width: percent(value) }} />
				{threshold !== undefined && (
					<div className="absolute inset-y-0 w-px bg-gray-9" style={{ left: percent(threshold) }} />
				)}
			</div>
			<span className="text-xs tabular-nums text-gray-11">{percent(value)}</span>
		</div>
	);
}

export function DecisionCard({ decision }: { decision: DecisionEntry }) {
	const { refresh } = useHome();
	const [busy, setBusy] = useState<"confirm" | "dismiss" | null>(null);
	const [error, setError] = useState<string | null>(null);

	const act = async (action: "confirm" | "dismiss") => {
		setBusy(action);
		setError(null);
		try {
			await postJson(`/api/decisions/${decision.id}/action`, { action });
			await refresh();
		} catch (failure) {
			setError(failure instanceof Error ? failure.message : "The action was not recorded.");
		} finally {
			setBusy(null);
		}
	};

	const needsPerson = decision.to_person && decision.action === null;
	return (
		<Card className="flex flex-col gap-4">
			<div className="flex gap-3 items-start">
				<div className="flex justify-center items-center rounded-lg size-9 shrink-0 bg-gray-3">
					<FontAwesomeIcon
						icon={decision.source === "camera" ? faCamera : faPlug}
						className="text-gray-12 size-[14px]"
					/>
				</div>
				<div className="flex flex-col flex-1 gap-1 min-w-0">
					<p className="text-sm font-medium truncate text-gray-12">{headline(decision)}</p>
					<p className="text-xs text-gray-10">
						{decision.source === "camera" ? "Camera" : "Plug"} · {timeAgo(decision.time)} · model v
						{decision.model_version}
					</p>
				</div>
				<Confidence value={decision.confidence} threshold={decision.threshold} />
			</div>
			{decision.has_frame && (
				<div className="overflow-hidden relative w-full rounded-xl aspect-video bg-gray-3">
					{/* eslint-disable-next-line @next/next/no-img-element */}
					<img
						src={`/api/decisions/${decision.id}/frame.jpg`}
						alt="The frame the decision was made on"
						className="object-contain absolute inset-0 w-full h-full"
					/>
					<div className="absolute inset-0">
						<BoxOverlay boxes={boxesFrom(decision.attributes, decision.detail.frame_size ?? null)} />
					</div>
				</div>
			)}
			{decision.source === "plug" && decision.detail.window && (
				<PowerChart points={decision.detail.window} height={96} />
			)}
			{decision.to_person && (
				<div className="p-4 rounded-xl bg-gray-2">
					{decision.explanation ? (
						<p className="text-sm whitespace-pre-line text-gray-11">{decision.explanation}</p>
					) : decision.explanation_error ? (
						<p className="text-sm text-gray-11">{decision.explanation_error}</p>
					) : (
						<p className="text-sm text-gray-10">Writing the explanation on this computer…</p>
					)}
				</div>
			)}
			{needsPerson ? (
				<div className="flex gap-2 justify-end">
					<Button variant="gray" size="sm" disabled={busy !== null} onClick={() => act("dismiss")}>
						Dismiss
					</Button>
					<Button variant="dark" size="sm" disabled={busy !== null} onClick={() => act("confirm")}>
						Confirm
					</Button>
				</div>
			) : decision.action ? (
				<p className="text-xs text-right text-gray-10">
					{decision.action === "confirm" ? "Confirmed" : "Dismissed"} and recorded
				</p>
			) : null}
			{error && <p className="text-sm text-right text-red-500">{error}</p>}
		</Card>
	);
}
