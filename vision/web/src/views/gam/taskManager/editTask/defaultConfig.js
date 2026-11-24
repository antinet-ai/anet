export const getDefaultPoints = function (width, height, type, isFullScreen, edgeWidth) {
  let points = []
  const space = 10  // Margin from the image edge
  let rectHeight = edgeWidth ? edgeWidth : 200  // Height of the quadrilateral or hexagon
  if (type === 'quadrilateral') { // Quadrilateral, compatible with old quadrilateral data, counter-clockwise
    points = [
      {
        x: isFullScreen ? space : (width / 2.0 - (rectHeight - space * 2) / 2.0),
        y: isFullScreen ? space : (height / 2.0 - (rectHeight - space * 2) / 2.0),
      },
      {
        x: isFullScreen ? space : (width / 2.0 - (rectHeight - space * 2) / 2.0),
        y: isFullScreen ? (height - space) : (height / 2.0 + (rectHeight - space * 2) / 2.0),
      },
      {
        x: isFullScreen ? (width - space) : (width / 2.0 + (rectHeight - space * 2) / 2.0),
        y: isFullScreen ? (height - space) : (height / 2.0 + (rectHeight - space * 2) / 2.0),
      },
      {
        x: isFullScreen ? (width - space) : (width / 2.0 + (rectHeight - space * 2) / 2.0),
        y: isFullScreen ? space : (height / 2.0 - (rectHeight - space * 2) / 2.0),
      }
    ]
  } else if (type === 'hexagon') { // Polygon, clockwise
    points = [
      {
        x: isFullScreen ? space : (width / 2.0 - (rectHeight - space * 2) / 2.0),
        y: isFullScreen ? space : (height / 2.0),
      },
      {
        x: isFullScreen ? (width / 2.0) : (width / 2.0 - (rectHeight - space * 2) / 4.0),
        y: isFullScreen ? space : (height / 2.0 - (rectHeight - space * 2) / 2.0 * Math.sqrt(3) / 2),
      },
      {
        x: isFullScreen ? (width - space) : (width / 2.0 + (rectHeight - space * 2) / 4.0),
        y: isFullScreen ? space : (height / 2.0 - (rectHeight - space * 2) / 2.0 * Math.sqrt(3) / 2),
      },
      {
        x: isFullScreen ? (width - space) : (width / 2.0 + (rectHeight - space * 2) / 2.0),
        y: isFullScreen ? (height - space) : (height / 2.0),
      },
      {
        x: isFullScreen ? (width / 2.0) : (width / 2.0 + (rectHeight - space * 2) / 4.0),
        y: isFullScreen ? (height - space) : (height / 2.0 + (rectHeight - space * 2) / 2.0 * Math.sqrt(3) / 2),
      },
      {
        x: isFullScreen ? space : (width / 2.0 - (rectHeight - space * 2) / 4.0),
        y: isFullScreen ? (height - space) : (height / 2.0 + (rectHeight - space * 2) / 2.0 * Math.sqrt(3) / 2),
      },
    ]
  }
  return points
}

export const getDefaultPointsRatio = function (width, height, type, isFullScreen, edgeWidth) {
  let points = []
  points = getDefaultPoints(...arguments)
  const pointsRatio = points.map((item) => {
    return pointsToRatio(item, width, height)
  })
  return pointsRatio
}

export const getAssociatedAreaPoints = function (points) {

}


function pointsToRatio(point, width, height) {
  return {
    xRatio: (point.x / width).toFixed(6),
    yRatio: (point.y / height).toFixed(6)
  }
}

