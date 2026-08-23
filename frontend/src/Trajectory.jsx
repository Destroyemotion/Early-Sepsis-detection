/**
 * Sepsis Watch - the trajectory strip-chart.
 *
 * This is the centre of the dashboard, and it is a strip-chart rather than a
 * line graph on purpose: early detection is about *when* risk crosses the
 * alert threshold, not what it happens to be right now. The threshold is a
 * hairline across the plot, the crossing hour is marked, and the area under
 * the trace is tinted by which side of the line it is on.
 *
 * Hand-rolled SVG rather than a chart library: no dependency, and the axis is
 * hours-since-admission (h+0 ... h+N), which no default chart gives you.
 */

const W = 900 // viewBox units; the SVG scales to its container
const H = 210
const PAD = { top: 14, right: 14, bottom: 26, left: 38 }

export default function Trajectory({ points, threshold }) {
  if (!points?.length) return null

  const plotW = W - PAD.left - PAD.right
  const plotH = H - PAD.top - PAD.bottom

  const hours = points.map((p) => p.hour)
  const hMin = Math.min(...hours)
  const hMax = Math.max(...hours)
  const span = Math.max(1, hMax - hMin)

  const x = (h) => PAD.left + ((h - hMin) / span) * plotW
  const y = (r) => PAD.top + (1 - Math.min(1, Math.max(0, r))) * plotH

  const line = points.map((p, i) => `${i ? 'L' : 'M'}${x(p.hour)},${y(p.risk)}`).join(' ')
  const area =
    `M${x(points[0].hour)},${PAD.top + plotH} ` +
    points.map((p) => `L${x(p.hour)},${y(p.risk)}`).join(' ') +
    ` L${x(points[points.length - 1].hour)},${PAD.top + plotH} Z`

  // First hour the model would have fired. This is the number that matters:
  // the lead time the system buys the care team.
  const crossIdx = points.findIndex((p) => p.risk >= threshold)
  const cross = crossIdx >= 0 ? points[crossIdx] : null
  const latest = points[points.length - 1]
  const leadHours = cross ? latest.hour - cross.hour : null

  // Sparse ticks: every 6h if the stay is long, else every 3h.
  const step = span > 24 ? 12 : span > 12 ? 6 : 3
  const ticks = []
  for (let h = hMin; h <= hMax; h += step) ticks.push(h)
  if (ticks[ticks.length - 1] !== hMax) ticks.push(hMax)

  const yTicks = [0, 0.25, 0.5, 0.75, 1]

  // Drop the leading zero on fractions (.25) to keep the axis quiet, but never
  // on 1.00 -- ".00" at the top and ".00" at the bottom read as the same
  // number and make the whole chart ambiguous.
  const yLabel = (t) => (t >= 1 ? t.toFixed(2) : t.toFixed(2).slice(1))

  // The crossing annotation flips to the left of its rule when the crossing
  // happens near the right edge, so it never runs off the plot.
  const crossNearEnd = cross && x(cross.hour) > PAD.left + plotW * 0.62

  return (
    <div className="trace-wrap">
      <div className="trace">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          preserveAspectRatio="none"
          role="img"
          aria-label={
            `Sepsis risk from hour ${hMin} to hour ${hMax}. ` +
            `Latest ${latest.risk.toFixed(3)}. ` +
            (cross
              ? `First crossed the ${threshold} threshold at hour ${cross.hour}.`
              : `Never crossed the ${threshold} threshold.`)
          }
        >
          <defs>
            <linearGradient id="fillUnder" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--trace)" stopOpacity="0.30" />
              <stop offset="100%" stopColor="var(--trace)" stopOpacity="0.01" />
            </linearGradient>
            <clipPath id="aboveThreshold">
              <rect x="0" y="0" width={W} height={y(threshold)} />
            </clipPath>
          </defs>

          {/* Horizontal gridlines, quiet. */}
          {yTicks.map((t) => (
            <g key={t}>
              <line
                x1={PAD.left}
                x2={W - PAD.right}
                y1={y(t)}
                y2={y(t)}
                stroke="var(--line)"
                strokeWidth="1"
              />
              <text
                x={PAD.left - 8}
                y={y(t) + 3.5}
                textAnchor="end"
                fill="var(--faint)"
                fontFamily="var(--mono)"
                fontSize="9"
              >
                {yLabel(t)}
              </text>
            </g>
          ))}

          <path d={area} fill="url(#fillUnder)" />
          {/* The same area re-filled in red only where it sits above the
              threshold: the danger zone is shown, not just implied. */}
          <path d={area} fill="var(--alert)" opacity="0.16" clipPath="url(#aboveThreshold)" />

          {/* Alert threshold hairline. */}
          <line
            x1={PAD.left}
            x2={W - PAD.right}
            y1={y(threshold)}
            y2={y(threshold)}
            stroke="var(--alert)"
            strokeWidth="1"
            strokeDasharray="5 4"
            opacity="0.8"
          />
          <text
            x={W - PAD.right}
            y={y(threshold) - 6}
            textAnchor="end"
            fill="var(--alert)"
            fontFamily="var(--mono)"
            fontSize="9"
            letterSpacing="0.08em"
          >
            ALERT {threshold}
          </text>

          <path
            className="draw"
            d={line}
            fill="none"
            stroke="var(--trace)"
            strokeWidth="1.8"
            strokeLinejoin="round"
            strokeLinecap="round"
            vectorEffect="non-scaling-stroke"
          />

          {/* Crossing marker: a vertical drop plus the hour label. */}
          {cross && (
            <g>
              <line
                x1={x(cross.hour)}
                x2={x(cross.hour)}
                y1={PAD.top}
                y2={PAD.top + plotH}
                stroke="var(--alert)"
                strokeWidth="1"
                opacity="0.45"
              />
              <circle cx={x(cross.hour)} cy={y(cross.risk)} r="3.5" fill="var(--alert)" />
              <text
                x={x(cross.hour) + (crossNearEnd ? -7 : 7)}
                y={PAD.top + plotH - 8}
                textAnchor={crossNearEnd ? 'end' : 'start'}
                fill="var(--alert)"
                fontFamily="var(--mono)"
                fontSize="9.5"
              >
                crossed h+{cross.hour}
              </text>
            </g>
          )}

          {/* Current value. */}
          <circle
            cx={x(latest.hour)}
            cy={y(latest.risk)}
            r="3.5"
            fill="var(--bg)"
            stroke="var(--trace)"
            strokeWidth="1.8"
          />

          {/* Hour axis. */}
          <line
            x1={PAD.left}
            x2={W - PAD.right}
            y1={PAD.top + plotH}
            y2={PAD.top + plotH}
            stroke="var(--line-bright)"
            strokeWidth="1"
          />
          {ticks.map((h) => (
            <text
              key={h}
              x={x(h)}
              y={H - 8}
              textAnchor="middle"
              fill="var(--faint)"
              fontFamily="var(--mono)"
              fontSize="9"
            >
              h+{h}
            </text>
          ))}
        </svg>
      </div>

      <div className="trace-legend">
        <span className="chip">
          <i className="key" style={{ color: 'var(--trace)' }} /> hourly risk
        </span>
        <span className="chip">
          <i className="key dash" style={{ color: 'var(--alert)' }} /> alert threshold
        </span>
        {cross ? (
          <span className="chip" style={{ color: 'var(--alert)' }}>
            first crossed at h+{cross.hour}
            {leadHours > 0 ? ` · ${leadHours}h ago` : ' · this hour'}
          </span>
        ) : (
          <span className="chip" style={{ color: 'var(--ok)' }}>
            never crossed threshold
          </span>
        )}
      </div>
    </div>
  )
}
