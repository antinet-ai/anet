import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

// Menu bar template images (black, alpha only) of the Antinet mark: awake (solid) while the server
// runs, asleep (faint) while it doesn't. 54x44 px: macOS draws them 18pt tall.
//   swift scripts/tray-icons.swift src-tauri/icons
let (w, h) = (54, 44)
let radius: CGFloat = 20
func render(_ asleep: Bool, _ path: String) {
  let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
  // The mark's own coordinates (y down, a disk of radius 100 centred on 0,0) into the image.
  ctx.translateBy(x: CGFloat(w) / 2, y: CGFloat(h) / 2)
  ctx.scaleBy(x: radius / 100, y: -radius / 100)
  ctx.setFillColor(CGColor(gray: 0, alpha: asleep ? 0.45 : 1))
  ctx.fillEllipse(in: CGRect(x: -100, y: -100, width: 200, height: 200))
  // The "a" is cut out of the disk, so the menu bar shows through it.
  ctx.setBlendMode(.clear)
  ctx.translateBy(x: 0, y: 2)
  ctx.rotate(by: -3.5 * .pi / 180)
  ctx.setLineWidth(11.5)
  ctx.setMiterLimit(10)
  ctx.setLineJoin(.miter)
  let points: [(CGFloat, CGFloat)] = [(-110, -22), (58, -22), (40.6, 29), (-64.9, 29), (-55, 0), (110, 0)]
  ctx.move(to: CGPoint(x: points[0].0, y: points[0].1))
  for point in points.dropFirst() { ctx.addLine(to: CGPoint(x: point.0, y: point.1)) }
  ctx.strokePath()
  let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil)!
  CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
  CGImageDestinationFinalize(dest)
}
let dir = CommandLine.arguments[1]
render(false, "\(dir)/tray-awake.png")
render(true, "\(dir)/tray-asleep.png")
