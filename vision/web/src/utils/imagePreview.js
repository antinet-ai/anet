import { createApp } from 'vue'
import { ImgView } from '@/components/ImgView'

/**
 * Image preview helper
 * @param {string|Array} images - Image URL or array of image URLs
 * @param {string} titleName - Optional title
 */
export function showImagePreview(images, titleName = '') {
  // Create a container element
  const container = document.createElement('div')
  document.body.appendChild(container)
  
  // Create the Vue app instance
  const imgViewApp = createApp(ImgView, {
    urlList: Array.isArray(images) ? images : [images],
    titleName,
    onClose: () => {
      // Clean up on close
      imgViewApp.unmount()
      document.body.removeChild(container)
    }
  })
  
  // Mount into the container
  imgViewApp.mount(container)
}

export default showImagePreview