!        PURPOSE: Program to calculate the degrees of a network A(ai,j) and its cumulative degree
!                 distribution.
!
!        INPUT: Adjacency matrix A ←file: adjacency***.dat, ***=CRT,SMW,RND,PRL
!               A file with the #of vertices with degree(k) ←file: abcIN***.dat
!
!        OUTPUT: Degree distribution =#of vertices with degree(k) as a function of k → file
!                degrOUT.dat
!
!----------------------------------------------------------------------------------------------
      program degree
      implicit none
      integer i,j,n,ndegrees
      parameter (n=68,ndegrees=7)
      integer adj(1:n,1:n),degr(1:n),NumK(1:n)
      real*8 sum1,cdf
      external cdf

      open(1,file='adjacencySMW.dat')
      open(2,file='degrOUT.dat')
      open(3,file='abcINSMW.dat')
      do i=1,n
       read(1,*) (adj(i,j),j=1,n)
      enddo
      close(1)

         do i=1,n
          degr(i)=0
          NumK(i)=0
         enddo

       do i=1,n
        do j=1,n
         degr(i)=degr(i) +adj(i,j)
        enddo
        print*,degr(i)
       enddo

       do i=1,n
        write(2,*) degr(i)
       enddo
       close(2)

      do i=1,ndegrees
       read(3,*) NumK(i)
      enddo
      close(3)

      do i=1,n
       write(4,*) real(NumK(i))/n,i
       write(15,*) cdf(NumK,n,i),i
      enddo

!      print*, cdf(NumK,n,5),cdf(NumK,n,8)
      close(4)
      stop
      end

!     cumulative distribution function
      real*8 function cdf(NK,n,kmax)
      implicit none
      integer n,i,kmax
      integer NK(1:n)
      real*8 sum1

      do i=1,kmax-1
       sum1=sum1+NK(i)
      enddo

      cdf=(n-sum1)/real(N)
      return
      end
