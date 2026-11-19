"use client";

import { Confidence } from "@/components/DecisionCard";
import { PageTitle, SourceProblem } from "@/components/PageTitle";
import { PowerChart } from "@/components/PowerChart";
import { timeAgo, useHome } from "@/components/useHome";
import { Card } from "@/ui/Card";

export default function Energy() {
	const { state } = useHome();
	const energy = state?.energy.value ?? null;
	const history = state?.power_history ?? [];
	const watts = history.map(([, value]) => value);
	const average = watts.length ? watts.reduce((sum, value) => sum + value, 0) / watts.length : null;

	return (
		<>
			<PageTitle title="Energy" />
			<Card className="flex flex-col gap-4">
				<div className="flex justify-between items-center">
					<p className="text-sm font-medium text-gray-12">Last {Math.round(history.length / 60)} minutes</p>
					<p className="text-xs tabular-nums text-gray-10">
						{average !== null ? `Average ${average.toFixed(1)} W` : ""}
					</p>
				</div>
				<PowerChart points={watts} height={240} />
				<SourceProblem error={state?.plug.error ?? null} since={state?.plug.value_time ? timeAgo(state.plug.value_time) : null} />
			</Card>
			<Card className="flex flex-col gap-4 max-w-lg">
				<p className="text-sm font-medium text-gray-12">Pattern</p>
				{energy === null ? (
					<p className="text-sm text-gray-10">Waiting for the plug.</p>
				) : energy.phase === "reference" ? (
					<>
						<p className="text-sm text-gray-11">
							Learning this load's usual pattern. Keep it running as it usually does.
						</p>
						<div className="overflow-hidden w-full h-1.5 rounded-full bg-gray-4">
							<div
								className="h-full rounded-full transition-all duration-200 bg-brand-9"
								style={{ width: `${(energy.held / energy.needed) * 100}%` }}
							/>
						</div>
						<p className="text-xs tabular-nums text-gray-10">
							{energy.held} of {energy.needed} readings
						</p>
					</>
				) : (
					<div className="flex justify-between items-center">
						<p className="text-sm text-gray-11">
							{energy.label === "real" ? "The pattern changed" : "Pattern as usual"}
							{energy.attributes.urgency ? ` · ${energy.attributes.urgency} urgency` : ""}
						</p>
						<Confidence value={energy.confidence} />
					</div>
				)}
				<SourceProblem error={state?.energy.error ?? null} since={null} />
			</Card>
		</>
	);
}
