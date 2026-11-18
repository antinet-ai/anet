"use client";

import Link from "next/link";
import { boxesFrom, CameraView } from "@/components/CameraView";
import { Confidence, DecisionCard } from "@/components/DecisionCard";
import { PageTitle, SourceProblem } from "@/components/PageTitle";
import { PowerChart } from "@/components/PowerChart";
import { useDetections } from "@/components/useDetections";
import { timeAgo, useHome } from "@/components/useHome";
import { Card } from "@/ui/Card";

export default function Overview() {
	const { state, decisions, agentError } = useHome();
	const live = useDetections();
	const detection = live.detection ?? state?.detection.value ?? null;
	const plug = state?.plug.value ?? null;
	const energy = state?.energy.value ?? null;
	const waiting = (decisions ?? []).filter((item) => item.to_person && item.action === null).slice(0, 3);
	const power = (state?.power_history ?? []).slice(-120).map(([, watts]) => watts);

	return (
		<>
			<PageTitle title="Overview" />
			{agentError && <p className="text-sm text-gray-11">{agentError}</p>}
			<div className="grid grid-cols-1 gap-4 xl:grid-cols-[3fr_2fr]">
				<Card className="flex flex-col gap-4">
					<div className="flex justify-between items-center">
						<p className="text-sm font-medium text-gray-12">Camera</p>
						{detection && <Confidence value={detection.confidence} />}
					</div>
					<CameraView
						streamUrl={state?.camera.value_time ? "/api/camera/stream" : null}
						boxes={detection ? boxesFrom(detection.attributes, detection.frame_size) : []}
					/>
					<div className="flex justify-between items-center">
						<p className="text-sm text-gray-11">
							{detection
								? detection.label === "nothing"
									? "Nothing in view"
									: (detection.attributes.objects ?? detection.label).replaceAll(":", " ").replaceAll(",", ", ").replaceAll("-", " ")
								: "Waiting for the first frame"}
						</p>
						<p className="text-xs tabular-nums text-gray-10">
							{live.perSecond > 0 ? `${live.perSecond} detections/s` : timeAgo(state?.camera.value_time ?? null)}
						</p>
					</div>
					<SourceProblem error={state?.camera.error ?? null} since={state?.camera.value_time ? timeAgo(state.camera.value_time) : null} />
					<SourceProblem error={state?.detection.error ?? null} since={null} />
				</Card>
				<Card className="flex flex-col gap-4">
					<div className="flex justify-between items-center">
						<p className="text-sm font-medium text-gray-12">Power</p>
						<p className="text-xs text-gray-10">{plug ? (plug.on ? "On" : "Off") : ""}</p>
					</div>
					<p className="text-3xl font-medium tabular-nums text-gray-12">
						{plug ? `${plug.watts.toFixed(1)} W` : "–"}
					</p>
					<PowerChart points={power} />
					<p className="text-sm text-gray-11">
						{energy === null
							? "Waiting for the plug"
							: energy.phase === "reference"
								? `Learning this load's usual pattern: ${energy.held} of ${energy.needed} readings`
								: energy.label === "real"
									? "The pattern changed"
									: "Pattern as usual"}
					</p>
					<SourceProblem error={state?.plug.error ?? null} since={state?.plug.value_time ? timeAgo(state.plug.value_time) : null} />
					<SourceProblem error={state?.energy.error ?? null} since={null} />
				</Card>
			</div>
			<div className="flex flex-col gap-4">
				<div className="flex justify-between items-center">
					<p className="text-lg font-medium text-gray-12">Needs you</p>
					<Link href="/decisions" className="text-sm text-gray-10 hover:text-gray-12 transition-colors duration-200">
						All decisions
					</Link>
				</div>
				{waiting.length === 0 ? (
					<p className="text-[15px] text-gray-10">Nothing is waiting for you.</p>
				) : (
					<div className="grid grid-cols-1 gap-4 lg:grid-cols-2 2xl:grid-cols-3">
						{waiting.map((decision) => (
							<DecisionCard key={decision.id} decision={decision} />
						))}
					</div>
				)}
			</div>
		</>
	);
}
