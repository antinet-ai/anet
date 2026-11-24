import { createRouter, createWebHashHistory } from 'vue-router'
import LoginPage from '../views/LoginPage.vue'
import MainLayout from '../views/main/index.vue'
import { isSignedIn } from '@/utils/visionApi'

const routes = [
  {
    path: '/boxLogin',
    name: 'boxLogin',
    component: LoginPage
  },
  // Dashboard screen: a standalone route without the main layout
  {
    path: '/bigScreen/warnningScreen',
    name: 'WarnningScreen',
    component: () => import('../views/box/bigScreen/warnningScreen/index.vue')
  },
  {
    path: '/',
    component: MainLayout,
    redirect: '/home',
    children: [
      {
        path: '/home',
        name: 'Home',
        component: () => import('../views/home/index.vue')
      },
      {
        path: '/imageAnalysis',
        name: 'ImageAnalysis',
        component: () => import('../views/gam/imageAnalysis/index.vue')
      },
      {
        path: '/eventQuery/alarmRecord',
        name: 'AlarmRecord',
        component: () => import('../views/box/eventQuery/alarmRecord/index.vue')
      },
      {
        path: '/eventQuery/faceBody',
        name: 'FaceBody',
        component: () => import('../views/box/eventQuery/faceBody/index.vue')
      },
      {
        path: '/eventQuery/carStatistics',
        name: 'CarStatistics',
        component: () => import('../views/box/eventQuery/carStatistics/index.vue')
      },
      {
        path: '/eventQuery/trafficStatistics',
        name: 'TrafficStatistics',
        component: () => import('../views/box/eventQuery/trafficStatistics/index.vue')
      },
      {
        path: '/gam/taskManager/taskmanagement',
        name: 'TaskManagement',
        component: () => import('../views/gam/taskManager/index.vue')
      },
      {
        path: '/videoAccess',
        name: 'VideoAccess',
        component: () => import('../views/box/videoAccess/wrapper.vue')
      },
      {
        path: '/gam/taskManager/realEditingTask',
        name: 'RealEditingTask',
        component: () => import('../views/gam/taskManager/editTask/serviceConfig.vue')
      },
      {
        path: '/dataDocking/index',
        name: 'DataDocking',
        component: () => import('../views/box/dataDocking/index.vue')
      },
      {
        path: '/gam/countManagement',
        name: 'CountManagement',
        component: () => import('../views/gam/countManagement/algorithmicManagement/algorithmicIndex.vue')
      },
      {
        path: '/gam/atomicModel',
        name: 'AtomicModel',
        component: () => import('../views/gam/countManagement/atomicModel/index.vue')
      },
      {
        path: '/gam/arrangeDetail',
        name: 'ArrangeDetail',
        component: () => import('../views/gam/countManagement/arrangeDetail/index.vue')
      }, {
        path: '/gam/modelConfig',
        name: 'ModelConfig',
        component: () => import('../views/gam/countManagement/modelConfig/index.vue')
      },
      {
        path: '/basePicManagement/people',
        name: 'PeopleBase',
        component: () => import('@/views/box/basePicManagement/people/index.vue')
      },
      {
        path: '/basePicManagement/workClothes',
        name: 'WorkClothes',
        component: () => import('@/views/box/basePicManagement/workClothes/index.vue')
      },
      {
        path: '/basePicManagement/item',
        name: 'ItemBase',
        component: () => import('@/views/box/basePicManagement/item/index.vue')
      },
      {
        path: '/audioManagement/audio',
        name: 'AudioManagement',
        component: () => import('@/views/box/audioManagement/audio/index.vue')
      },
      {
        path: '/peripheralManagement/sound',
        name: 'SoundManagement',
        component: () => import('@/views/box/peripheralManagement/sound/index.vue')
      },
      {
        path: '/strategyManagement/linkageStrategy',
        name: 'LinkageStrategy',
        component: () => import('@/views/box/strategyManagement/linkageStrategy/index.vue')
      },
      // System management
      // System settings
      {
        path: '/systemManagement/systemConfig',
        name: 'systemConfig',
        component: () => import('@/views/box/systemManagement/systemConfig/index.vue')
      },
      // Network settings
      {
        path: '/systemManagement/netConfig',
        name: 'netConfig',
        component: () => import('@/views/box/systemManagement/netConfig/index.vue')
      },
      // System maintenance
      {
        path: '/systemManagement/systemMaintain',
        name: 'systemMaintain',
        component: () => import('@/views/box/systemManagement/systemMaintain/index.vue')
      },
      // Personalization
      {
        path: '/systemManagement/customConfig',
        name: 'customConfig',
        component: () => import('@/views/box/systemManagement/customConfig/index.vue')
      },
    ]
  },
  // 404 catch-all route: must come last
  {
    path: '/:pathMatch(.*)*',
    name: 'NotFound',
    redirect: (to) => {
      // The root path redirects to the login page
      if (to.path === '/') {
        return '/boxLogin'
      }
      // Any other unmatched route redirects to the home page
      return '/home'
    }
  }
]

const router = createRouter({
  history: createWebHashHistory(),
  routes
})

// Route guard
router.beforeEach((to, from, next) => {
  console.log('Route change:', from.path, '->', to.path)

  const token = isSignedIn()

  // The login page is always allowed
  if (to.path === '/boxLogin') {
    // Already signed in: redirect to the home page
    if (token) {
      next('/home')
    } else {
      next()
    }
    return
  }

  // Any other page without a token redirects to the login page
  if (!token) {
    next('/boxLogin')
    return
  }

  // A token is present: continue
  next()
})

// Router error handling
router.onError((error) => {
  console.error('Router error:', error)
})

export default router
